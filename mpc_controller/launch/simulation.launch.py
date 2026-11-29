"""Starts the arm simulation, the MPC controller and RViz."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    description = get_package_share_directory("planar_arm_robot_description")
    controller = get_package_share_directory("mpc_controller")

    with open(os.path.join(description, "urdf", "planar_robot.urdf")) as f:
        urdf = f.read()

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        Node(package="robot_state_publisher",
             executable="robot_state_publisher",
             parameters=[{"robot_description":
                          ParameterValue(urdf, value_type=str)}]),
        Node(package="mpc_controller", executable="plant", output="screen"),
        Node(package="mpc_controller", executable="controller",
             output="screen"),
        Node(package="mpc_controller", executable="visualizer"),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", os.path.join(controller, "rviz",
                                           "simulation.rviz")],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
