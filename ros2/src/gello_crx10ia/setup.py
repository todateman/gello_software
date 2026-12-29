from glob import glob
import os
from setuptools import find_packages, setup

package_name = "gello_crx10ia"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "numpy", "pyyaml"],
    zip_safe=True,
    maintainer="CRX GELLO Maintainer",
    maintainer_email="robotics@example.com",
    description="GELLO leader-arm ROS 2 teleoperation package for the FANUC CRX-5iA, 10iA, 10iA/L and 20iA/L.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "gello_leader = gello_crx10ia.leader_node:main",
            "gello_teleop_bridge = gello_crx10ia.teleop_bridge_node:main",
            "gello_gripper_bridge = gello_crx10ia.gripper_bridge_node:main",
            "gello_enable = gello_crx10ia.enable_cli:main",
            "gello_calibrate = gello_crx10ia.calibrate_cli:main",
            "gello_set_baudrate = gello_crx10ia.set_baudrate_cli:main",
        ],
    },
)
