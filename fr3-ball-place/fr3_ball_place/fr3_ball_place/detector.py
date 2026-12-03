"""ball_place_detector: RealSense -> ball and support positions, shown in the twin.

Subscribes to the colour image and the depth aligned to it (fr3_cameras), looks up the camera's
calibrated pose in TF (fr3_link0 -> colour optical frame) and runs detect.detect at `rate` Hz.
Positions are smoothed (median of the last frames). Publishes
  /ball_place/detections   std_msgs/String (JSON, base frame, m): {"stamp", "ball": {"centre",
                           "radius", "steady"} | null, "support": {"top", "radius", "height", "steady"} | null}
  /twin/objects            visualization_msgs/MarkerArray: the ball (sphere) and the support
                           (cylinder) for the twin to draw; they vanish 2 s after detection stops.
Read-only: it never commands the robot.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
import yaml
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .detect import Smoother, detect, quat_matrix

BASE = "fr3_link0"
NS = "ball_place"


def _image(msg: Image) -> np.ndarray:
    if msg.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return a if msg.encoding == "rgb8" else a[..., ::-1]
    if msg.encoding in ("16UC1", "mono16"):
        a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, : msg.width]
        return a.astype(np.float32) / 1000.0  # mm -> m
    if msg.encoding == "32FC1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, : msg.width].copy()
    raise ValueError(f"unsupported encoding {msg.encoding}")


class Detector(Node):
    def __init__(self):
        super().__init__("ball_place_detector")
        p = self.declare_parameter
        self.rate = p("rate", 5.0).value
        self.max_skew = p("max_skew", 0.05).value  # s between the colour and depth frames
        # The RealSense calibration (fr3_cameras publishes its pose as TF) was solved with depth
        # multiplied by depth_scale; without it every point is ~1.7 % too close to the camera.
        calib = os.path.expanduser(p("calibration", "~/workspace/telekinesis-fr3/fr3/scripts/camera_extrinsics.yaml").value)
        self.depth_scale = p("depth_scale", 0.0).value
        if self.depth_scale <= 0.0:
            try:
                with open(calib) as f:
                    self.depth_scale = float(yaml.safe_load(f)["depth_scale"])
            except (OSError, KeyError, TypeError, ValueError):
                self.depth_scale = 1.0
                self.get_logger().warning(f"no depth_scale in {calib}: using 1.0 (positions ~1.7 % off)")
        self.get_logger().info(f"depth scale {self.depth_scale:.4f}")
        self.color_msg = self.depth_msg = self.K = None
        self.tf = Buffer()
        TransformListener(self.tf, self)
        s = qos_profile_sensor_data
        self.create_subscription(Image, p("color_topic", "/realsense/color/image_raw").value, self._on_color, s)
        self.create_subscription(Image, p("depth_topic", "/realsense/aligned_depth_to_color/image_raw").value, self._on_depth, s)
        self.create_subscription(CameraInfo, p("info_topic", "/realsense/color/camera_info").value, self._on_info, 10)
        self.det_pub = self.create_publisher(String, "/ball_place/detections", 10)
        self.obj_pub = self.create_publisher(MarkerArray, "/twin/objects", 10)
        self.ball_f, self.sup_f = Smoother(), Smoother()
        self.ball_r = self.sup_geom = None
        self.last_report = 0.0
        self.create_timer(1.0 / self.rate, self._tick)
        self.get_logger().info("waiting for colour, aligned depth, camera_info and the camera's TF")

    def _on_color(self, msg):
        self.color_msg = msg

    def _on_depth(self, msg):
        self.depth_msg = msg

    def _on_info(self, msg):
        self.K = np.array(msg.k, float).reshape(3, 3)

    def _tick(self):
        c, d = self.color_msg, self.depth_msg
        if c is None or d is None or self.K is None:
            return
        tc = c.header.stamp.sec + c.header.stamp.nanosec * 1e-9
        td = d.header.stamp.sec + d.header.stamp.nanosec * 1e-9
        if abs(tc - td) > self.max_skew:
            return
        try:
            t = self.tf.lookup_transform(BASE, c.header.frame_id, rclpy.time.Time()).transform
        except Exception as e:  # noqa: BLE001
            return self._report(f"no TF {BASE} -> {c.header.frame_id}: {e}")
        T = np.eye(4)
        T[:3, :3] = quat_matrix([t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w])
        T[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
        ball, sup, _ = detect(_image(c), _image(d), self.K, T, self.depth_scale)
        b = self.ball_f.add(None if ball is None else np.r_[ball.centre, ball.radius])
        s = self.sup_f.add(None if sup is None else np.r_[sup.top, sup.radius, sup.height])
        out = {"stamp": tc,
               "ball": None if b is None else {"centre": b[:3].round(4).tolist(), "radius": round(float(b[3]), 4),
                                               "steady": self.ball_f.steady()},
               "support": None if s is None else {"top": s[:3].round(4).tolist(), "radius": round(float(s[3]), 4),
                                                  "height": round(float(s[4]), 4), "steady": self.sup_f.steady()}}
        self.det_pub.publish(String(data=json.dumps(out)))
        self.obj_pub.publish(MarkerArray(markers=self._markers(b, s, c.header.stamp)))
        self._report(f"ball {'-' if b is None else np.round(b[:3], 3).tolist()}, "
                     f"support {'-' if s is None else np.round(s[:3], 3).tolist()}")

    def _markers(self, b, s, stamp) -> list[Marker]:
        out = []
        for i, kind, val in ((0, Marker.SPHERE, b), (1, Marker.CYLINDER, s)):
            if val is None:
                continue
            m = Marker(ns=NS, id=i, type=kind, action=Marker.ADD, lifetime=Duration(sec=2))
            m.header.frame_id, m.header.stamp = BASE, stamp
            m.pose.orientation.w = 1.0
            if kind == Marker.SPHERE:
                (m.pose.position.x, m.pose.position.y, m.pose.position.z), r = val[:3], val[3]
                m.scale.x = m.scale.y = m.scale.z = 2 * r
                m.color.r, m.color.g, m.color.b = 1.0, 0.85, 0.05
            else:
                top, r, h = val[:3], val[3], val[4]
                m.pose.position.x, m.pose.position.y, m.pose.position.z = top[0], top[1], top[2] - h / 2
                m.scale.x = m.scale.y = 2 * r
                m.scale.z = h
                m.color.r, m.color.g, m.color.b = 0.22, 0.22, 0.24  # dark grey (the scene lights wash out lighter greys)
            m.color.a = 1.0
            out.append(m)
        return out

    def _report(self, text: str):
        if time.monotonic() - self.last_report > 5.0:
            self.last_report = time.monotonic()
            self.get_logger().info(text)


def main():
    rclpy.init()
    node = Detector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
