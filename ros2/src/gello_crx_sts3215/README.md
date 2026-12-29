# GELLO for FANUC CRX with FEETECH STS3215 servos (ROS 2)

Teleoperates a FANUC CRX-5iA, 10iA, 10iA/L or 20iA/L from a GELLO leader arm.
It reads the FEETECH STS3215 servos of the leader, applies safety limits, and
sends joint commands to the controllers of FANUC's
[fanuc_driver](https://github.com/FANUC-CORPORATION/fanuc_driver).

For a leader arm with DYNAMIXEL XL330 servos, use
[`gello_crx10ia`](../gello_crx10ia/README.md) instead.

> ⚠️ **This package has not been tested on a real robot.** It has only been run
> with simulated servos. Check every joint in simulation first, start slowly,
> and keep the emergency stop within reach.
> The software limits here do not replace the robot's own safety functions.

## Supported robots

`robot_model` sets the joint limits and top speeds, taken from FANUC's
[URDFs](https://github.com/FANUC-CORPORATION/fanuc_description).

| `robot_model` | Robot | J1 / J3 limits (deg) | Top speed J1 to J6 (deg/s) |
|---|---|---|---|
| `crx5ia` | CRX-5iA | ±200 / -68 to 248 | 150, 150, 180, 225, 225, 225 |
| `crx10ia` | CRX-10iA | ±190 / -71 to 251 | 120, 120, 180, 180, 180, 180 |
| `crx10ia_l` | CRX-10iA/L | ±179.9 / ±270 | 120, 120, 180, 180, 180, 180 |
| `crx20ia_l` | CRX-20iA/L | ±179.9 / ±270 | 80, 80, 120, 112.5, 90, 112.5 |

> ⚠️ The single-arm launch files default to `robot_model:=crx10ia`, and this
> **overrides** the `robot_model` in your YAML file. Always pass `robot_model`,
> also when you pass `config_file`. The CRX-20iA/L is slower than the
> CRX-10iA/L although both use the same leader arm.

## Build

Needs ROS 2 Humble or Jazzy. From the `ros2` folder of this repository:

```bash
pip install feetech-servo-sdk
rosdep install --from-paths src/gello_crx_sts3215 --ignore-src -r -y
colcon build --packages-select gello_crx_sts3215
source install/setup.bash
```

On Ubuntu 24.04 (Jazzy), add `--break-system-packages` to the `pip` command or use
a virtual environment.

Install `fanuc_msgs` from fanuc_driver as well before using a real robot.
Without it the bridge cannot see robot errors or emergency stops, and only logs
a warning.

Your user needs access to the serial port. Log in again after running this:

```bash
sudo usermod -aG dialout $USER
```

## Set up the leader arm

> ⚠️ **Never connect a 12 V supply** to the 7.4 V servos of this arm (C001,
> C044 and C046). Use 5 V.

1. Before assembly, connect the servos one at a time and assign IDs 1 to 6 for
   J1 to J6 and ID 7 for the gripper trigger. They all ship as ID 1 at 1 Mbps.

   ```bash
   ros2 run gello_crx_sts3215 gello_setup_motors --port /dev/serial/by-id/<YOUR_ADAPTER>
   ```

2. After assembly, calibrate the joint signs, offsets and gripper range:

   ```bash
   ros2 run gello_crx_sts3215 gello_calibrate --robot-model <MODEL> \
     --port /dev/serial/by-id/<YOUR_ADAPTER>
   ```

   Do not skip the joint signs. The defaults in the config files assume that
   the STS3215 counts clockwise, which has not been confirmed on real servos.

3. Paste the printed YAML into `config/<MODEL>_single.yaml`, or into
   `config/crx10ia_dual.yaml` for two arms, and rebuild.

The motors run with torque off, so the rubber bands and your hand carry the
arm.

## Run

Try it without a leader arm first. `use_mock:=true` simulates the servos, and
`mock_sine_demo:=true` makes them move.

```bash
# Terminal 1: FANUC driver with a simulated robot
ros2 launch fanuc_forward_command fanuc_forward_command.launch.py \
  robot_model:=<MODEL> use_mock:=true launch_rviz:=true

# Terminal 2: teleoperation
ros2 launch gello_crx_sts3215 gello_teleop_single.launch.py robot_model:=<MODEL> use_mock:=true

# Terminal 3: [e] to engage, [space] to stop
ros2 run gello_crx_sts3215 gello_enable
```

Then drop `use_mock:=true` in terminal 2 to use the leader arm with the
simulated robot, and check the direction of each joint.

For a real robot, start the driver with `use_mock:=false robot_ip:=<ROBOT_IP>`
and enable external control:

```bash
# This raises the robot's speed override to 100 %. Clear the area first.
ros2 service call /fanuc_gpio_controller/switch_control_state \
  fanuc_msgs/srv/SwitchControlState "{status: 1}"

ros2 launch gello_crx_sts3215 gello_teleop_single.launch.py \
  robot_model:=<MODEL> velocity_scale_override:=0.15
```

Move the leader close to the pose of the robot before you engage.

`gello_enable` is a switch, not a hold-to-run button: after you press `e` it
stays enabled until you press space or the program stops.

### Two arms

The arms run in the `/larm` and `/rarm` namespaces, configured in
`config/crx10ia_dual.yaml`:

```bash
ros2 launch gello_crx_sts3215 gello_teleop_dual.launch.py velocity_scale_override:=0.15
ros2 run gello_crx_sts3215 gello_enable --namespaces /larm /rarm
```

### MoveIt / joint_trajectory_controller

```bash
ros2 launch gello_crx_sts3215 gello_teleop_single.launch.py robot_model:=crx10ia \
  config_file:=$(ros2 pkg prefix --share gello_crx_sts3215)/config/crx10ia_single_jtc.yaml
```

## Safety behaviour

The bridge starts in `IDLE` and sends no commands until you engage.

| State | Meaning |
|---|---|
| `IDLE` | No commands |
| `SYNCING` | The robot moves slowly to the leader's pose |
| `ENGAGED` | The robot follows the leader |
| `FAULT` | Stopped. Disable, then engage again to continue |

- **Engaging** is refused if any joint differs by more than
  `max_engage_error_rad` (0.6 rad, about 34°).
- **Speed** is limited to `velocity_scale` (25 % by default) of the robot's top
  speed. Acceleration is limited too, and the leader signal is filtered.
- **Joint limits** are the robot's limits minus `limit_margin_deg` (5°).
  Narrow them per joint with `soft_limits_deg`.
- **Back to `IDLE`** when the enable signal, the leader or the robot's joint
  states stop arriving. A lost servo connection counts as a missing leader.
  If the connection returns while enable is still on, the robot syncs and
  follows again by itself, so press space before you reconnect a cable.
- **`FAULT`** on a jump in the leader signal, a robot error, an emergency stop
  or an enabled teach pendant. The last three need `fanuc_msgs`.

## Topics

Relative to the node namespace, except where the YAML sets a full topic name.

| Topic | Type | |
|---|---|---|
| `leader/joint_states` | `sensor_msgs/JointState` | Leader pose |
| `leader/gripper_command` | `std_msgs/Float64` | Trigger, 0 open to 1 closed |
| `leader/bus_error_count` | `std_msgs/Int32` | Failed servo reads |
| `teleop/enable` | `std_msgs/Bool` | Enable signal, repeat faster than every 0.5 s |
| `teleop/state` | `std_msgs/String` | State from the table above |
| `teleop/filtered_command` | `sensor_msgs/JointState` | Command sent to the robot |

## Test

The tests also run without ROS 2:

```bash
cd src/gello_crx_sts3215 && PYTHONPATH=. pytest test
```

## Hardware

Printable parts, BOM and assembly steps for the matching leader arm are in the
[gello_mechanical fork](https://github.com/todateman/gello_mechanical/tree/crx10-12a/fanuc_crx_sts3215).
