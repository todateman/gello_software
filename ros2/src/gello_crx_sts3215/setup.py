from glob import glob
import os
from setuptools import find_packages, setup

package_name = "gello_crx_sts3215"

setup(
    name=package_name,
    version="0.2.0",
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
    description="FEETECH STS3215 GELLO leader-arm ROS 2 teleoperation package for FANUC CRX series.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "gello_leader = gello_crx_sts3215.leader_node:main",
            "gello_teleop_bridge = gello_crx_sts3215.teleop_bridge_node:main",
            "gello_gripper_bridge = gello_crx_sts3215.gripper_bridge_node:main",
            "gello_enable = gello_crx_sts3215.enable_cli:main",
            "gello_calibrate = gello_crx_sts3215.calibrate_cli:main",
            "gello_setup_motors = gello_crx_sts3215.setup_motors_cli:main",
        ],
    },
)
