from glob import glob

from setuptools import setup

package_name = "mpc_controller"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Sunpreet Kochhar",
    maintainer_email="sunpreet.kochhar@yahoo.com",
    description="Nonlinear MPC for a 2-link planar arm",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "plant = mpc_controller.plant_node:main",
            "controller = mpc_controller.controller_node:main",
            "visualizer = mpc_controller.visualizer_node:main",
        ],
    },
)
