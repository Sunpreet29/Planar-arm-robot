"""Publishes the reference circle and the end-effector trace for RViz."""
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

from .model import forward_kinematics
from .plant_node import JOINTS
from .trajectory import PERIOD, ee_reference

FRAME = "arm_plane"     # URDF frame whose x-y plane is the arm's plane


class VisualizerNode(Node):
    def __init__(self):
        super().__init__("visualizer")
        self.trace = deque(maxlen=250)      # one revolution (5 s of 20 ms steps)
        self.circle = ee_reference(np.linspace(0, PERIOD, 100)).T

        self.ref_pub = self.create_publisher(Path, "reference_path", 5)
        self.ee_pub = self.create_publisher(Path, "ee_path", 5)
        self.create_subscription(
            JointState, "joint_states", self.on_state, 10)
        self.create_timer(0.05, self.publish)

    def on_state(self, msg):
        q = [msg.position[msg.name.index(joint)] for joint in JOINTS]
        self.trace.append(forward_kinematics(q))

    def to_path(self, points):
        path = Path()
        path.header.frame_id = FRAME
        path.header.stamp = self.get_clock().now().to_msg()
        for x, y in points:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            path.poses.append(pose)
        return path

    def publish(self):
        self.ref_pub.publish(self.to_path(self.circle))
        self.ee_pub.publish(self.to_path(self.trace))


def main():
    rclpy.init()
    try:
        rclpy.spin(VisualizerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
