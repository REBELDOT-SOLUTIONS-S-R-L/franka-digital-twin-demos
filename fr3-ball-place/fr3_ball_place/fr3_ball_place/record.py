"""ball_place_record: save one RealSense frame for offline tests and replay (read-only).

Saves colour (RGB), aligned depth (mm), K and the calibrated camera pose (fr3_link0 -> colour
optical frame, t + quaternion xyzw) to a .npz:

    ros2 run fr3_ball_place record --ros-args -p file:=/tmp/frame.npz
"""

from __future__ import annotations

import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener


def main():
    rclpy.init()
    node = Node("ball_place_record")
    path = node.declare_parameter("file", "frame.npz").value
    got = {}
    tf = Buffer()
    TransformListener(tf, node)
    node.create_subscription(Image, "/realsense/color/image_raw", lambda m: got.setdefault("color", m), qos_profile_sensor_data)
    node.create_subscription(Image, "/realsense/aligned_depth_to_color/image_raw", lambda m: got.setdefault("depth", m), qos_profile_sensor_data)
    node.create_subscription(CameraInfo, "/realsense/color/camera_info", lambda m: got.setdefault("info", m), 10)
    end, T = time.monotonic() + 15.0, None
    while time.monotonic() < end and (len(got) < 3 or T is None):
        rclpy.spin_once(node, timeout_sec=0.1)
        if "color" in got and T is None:
            try:
                T = tf.lookup_transform("fr3_link0", got["color"].header.frame_id, rclpy.time.Time()).transform
            except Exception:  # noqa: BLE001
                pass
    if len(got) < 3 or T is None:
        node.get_logger().error(f"timed out: got {sorted(got)}, TF {'yes' if T else 'no'}")
        raise SystemExit(1)
    c, d = got["color"], got["depth"]
    color = np.frombuffer(c.data, np.uint8).reshape(c.height, c.step)[:, : c.width * 3].reshape(c.height, c.width, 3)
    if c.encoding == "bgr8":
        color = color[..., ::-1]
    depth = np.frombuffer(d.data, np.uint16).reshape(d.height, d.step // 2)[:, : d.width]
    r, t = T.rotation, T.translation
    np.savez_compressed(path, color=color, depth=depth, K=np.array(got["info"].k).reshape(3, 3),
                        t=np.array([t.x, t.y, t.z]), q=np.array([r.x, r.y, r.z, r.w]))
    node.get_logger().info(f"saved {path}")
    node.destroy_node()
    rclpy.shutdown()
