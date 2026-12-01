"""MPC node: for every new state on /joint_states, publishes joint torques."""
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from collections import deque

from .model import forward_kinematics
from .mpc import MPCController
from .plant_node import JOINTS
from .trajectory import ee_reference, state_reference


class ControllerNode(Node):
    def __init__(self):
        super().__init__("controller")
        self.mpc = MPCController()
        self.start = None       # stamp of the first state (ns)
        self.last = None        # stamp of the last state solved for (ns)
        self.tau = None
        self.solve_times = deque(maxlen=10)

        self.pub = self.create_publisher(
            Float64MultiArray, "effort_commands", 10)
        self.create_subscription(
            JointState, "joint_states", self.on_state, 10)

    def on_state(self, msg):
        stamp = Time.from_msg(msg.header.stamp).nanoseconds
        if self.start is None:
            self.start = stamp
        if stamp != self.last:      # a repeated state gets the same answer
            self.last = stamp
            self.solve(msg, (stamp - self.start) * 1e-9)
        self.pub.publish(
            Float64MultiArray(data=[float(v) for v in self.tau]))

    def solve(self, msg, t):
        # look joints up by name: the order in a message is not guaranteed
        i = [msg.name.index(joint) for joint in JOINTS]
        state = np.array([msg.position[k] for k in i]
                         + [msg.velocity[k] for k in i])

        tic = time.perf_counter()
        ref = state_reference(t + np.arange(self.mpc.N + 1) * self.mpc.dt)
        self.tau = self.mpc.solve(state, ref)
        solve_ms = 1000 * (time.perf_counter() - tic)
        self.solve_times.append(solve_ms)

        error = np.linalg.norm(
            forward_kinematics(state[:2]) - ee_reference(t))
        self.get_logger().info(
            f"t = {t:.1f} s, error = {1000 * error:.1f} mm, "
            f"solve = {solve_ms:.0f} ms, "
            f"(mean of last 10: {np.mean(self.solve_times):.1f} ms), "
            f"solver failures = {self.mpc.failures}",
            throttle_duration_sec=2.0)


def main():
    rclpy.init()
    try:
        rclpy.spin(ControllerNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
