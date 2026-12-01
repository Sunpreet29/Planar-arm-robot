"""Simulated arm: integrates the dynamics and publishes /joint_states.

The simulation runs in lockstep with the controller: the arm advances by one
control period only after a command for the current state has arrived. A slow
computer therefore gives slow motion, never an unstable arm.
"""
import casadi as ca
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from .model import rk4_step
from .mpc import TAU_MAX
from .simulate import START

JOINTS = ["base_link_to_link_1", "link_1_to_link_2"]   # names in the URDF
DT = 0.02           # simulated time per step, same as the MPC (s)
SUBSTEPS = 10       # integration steps per control period
RESEND = 25         # ticks without a command before the state is sent again


class PlantNode(Node):
    def __init__(self):
        super().__init__("plant")
        x, u = ca.SX.sym("x", 4), ca.SX.sym("u", 2)
        self.step = ca.Function("step", [x, u], [rk4_step(x, u, DT/SUBSTEPS)])
        self.state = START.copy()
        self.tau = None             # command waiting to be applied
        self.k = 0                  # number of simulation steps done
        self.idle = RESEND          # so the first tick publishes
        self.t0 = self.get_clock().now().nanoseconds

        self.pub = self.create_publisher(JointState, "joint_states", 10)
        self.create_subscription(
            Float64MultiArray, "effort_commands", self.on_command, 10)
        self.create_timer(DT, self.update)

    def on_command(self, msg):
        self.tau = np.clip(msg.data, -TAU_MAX, TAU_MAX)

    def update(self):
        if self.tau is not None:
            for _ in range(SUBSTEPS):
                self.state = np.array(self.step(self.state, self.tau)).ravel()
            self.k += 1
            self.tau = None
            self.publish_state()
        else:
            self.idle += 1
            if self.idle >= RESEND:     # controller not ready or message lost
                self.publish_state()

    def publish_state(self):
        msg = JointState()
        # the stamp carries simulation time: start time + k control periods
        msg.header.stamp = Time(
            nanoseconds=self.t0 + self.k * round(DT * 1e9)).to_msg()
        msg.name = JOINTS
        msg.position = self.state[:2].tolist()
        msg.velocity = self.state[2:].tolist()
        self.pub.publish(msg)
        self.idle = 0


def main():
    rclpy.init()
    try:
        rclpy.spin(PlantNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        rclpy.try_shutdown()
