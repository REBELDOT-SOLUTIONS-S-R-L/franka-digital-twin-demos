"""ball_place_replay: publish a recorded RealSense frame as if the camera were running (testing).

Plays a .npz written by record (color, depth in mm, K, and the calibrated camera pose t, q) on the
same topics as fr3_cameras, plus the static TF fr3_link0 -> realsense_color_optical_frame.
Refuses ROS domain 0 (the lab robot's) unless allow_domain_0:=true, so it cannot be mistaken
for the real camera.

    ros2 run fr3_ball_place replay --ros-args -p file:=data/frame.npz
"""

from __future__ import annotations

import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

FRAME = "realsense_color_optical_frame"


class Replay(Node):
    def __init__(self):
        super().__init__("ball_place_replay")
        f = np.load(self.declare_parameter("file", "").value)
        rate = self.declare_parameter("rate", 15.0).value
        self.color, self.depth, K = f["color"], f["depth"].astype(np.uint16), f["K"]
        h, w = self.depth.shape
        self.info = CameraInfo(height=h, width=w, k=K.flatten().tolist(), distortion_model="plumb_bob", d=[0.0] * 5)
        self.info.header.frame_id = FRAME
        self.pub_c = self.create_publisher(Image, "/realsense/color/image_raw", qos_profile_sensor_data)
        self.pub_d = self.create_publisher(Image, "/realsense/aligned_depth_to_color/image_raw", qos_profile_sensor_data)
        self.pub_i = self.create_publisher(CameraInfo, "/realsense/color/camera_info", 10)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id, tf.child_frame_id = "fr3_link0", FRAME
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, f["t"])
        q = f["q"]
        tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = map(float, q)
        self.static = StaticTransformBroadcaster(self)
        self.static.sendTransform(tf)
        self.create_timer(1.0 / rate, self._tick)

    def _tick(self):
        stamp = self.get_clock().now().to_msg()
        h, w = self.depth.shape
        c = Image(height=h, width=w, encoding="rgb8", step=w * 3, data=self.color.tobytes())
        d = Image(height=h, width=w, encoding="16UC1", step=w * 2, data=self.depth.tobytes())
        for m in (c, d, self.info):
            m.header.stamp, m.header.frame_id = stamp, FRAME
        self.pub_c.publish(c)
        self.pub_d.publish(d)
        self.pub_i.publish(self.info)


def main():
    rclpy.init()
    node = Replay()
    allow0 = node.declare_parameter("allow_domain_0", False).value
    if os.environ.get("ROS_DOMAIN_ID", "0") in ("", "0") and not allow0:
        node.get_logger().error("refusing ROS domain 0 (the lab robot's): set ROS_DOMAIN_ID, or allow_domain_0:=true")
        sys.exit(2)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
