# Galaxea R1 Lite Inference

Deploy OpenPI policies on a Galaxea R1 Lite / Stardust R1 robot with ROS 1 Noetic.
This adapter is aligned with the local `R1 Lite startup guide.pdf`.

The client script keeps the same OpenPI websocket payload used by the Agilex
temporal-smoothing client:

- `state`: 14-D `[left_6_joints, left_gripper, right_6_joints, right_gripper]`
- `images.top_head`
- `images.hand_right`
- `images.hand_left`
- `prompt`

The Galaxea-specific layer subscribes to HDAS feedback. Since pi0.5/kai0
policies use 14-D joint actions, the default command path is direct HDAS
`motor_control`, not the relaxed-IK end-effector pose topic.

## Startup From The Guide

Bring up CAN and the R1 Lite ROS stack first:

```bash
sudo ip link set dev can0 type can bitrate 1000000 dbitrate 5000000 fd on
sudo ip link set up can0
source {your_install_package_location}/install/setup.bash
roslaunch HDAS r1.launch
```

For the first check:

```bash
rosrun HDAS check_node
```

For arm/torso control, the guide starts:

```bash
roslaunch mobiman SampleA_left_arm_relaxed_ik_mit.launch
roslaunch mobiman SampleA_right_arm_relaxed_ik_mit.launch
roslaunch mobiman mmp_jointTrackerdemo.launch
```

Those relaxed-IK nodes expose `/motion_target/target_pose_arm_left` and
`/motion_target/target_pose_arm_right`. This OpenPI client instead executes
joint actions through `/motion_control/control_arm_left` and
`/motion_control/control_arm_right`.

## ROS Interfaces

Feedback:

- `/hdas/feedback_arm_left`
- `/hdas/feedback_arm_right`
- optional gripper feedback topics if present

Commands, default joint-action mode:

- `/motion_control/control_arm_left`
- `/motion_control/control_arm_right`
- `/motion_control/control_gripper_left`
- `/motion_control/control_gripper_right`

The startup guide does not list RGB camera topics. The script keeps the common
R1 HDAS compressed-image defaults below, but you should override them if your
camera launch exposes different names:

- `/hdas/camera_head/left_raw/image_raw_color/compressed`
- `/hdas/camera_wrist_left/color/image_raw/compressed`
- `/hdas/camera_wrist_right/color/image_raw/compressed`

Fallback command mode:

- `/motion_target/target_joint_state_arm_left`
- `/motion_target/target_joint_state_arm_right`
- `/motion_control/position_control_gripper_left`
- `/motion_control/position_control_gripper_right`

Use fallback mode only if your local mobiman package provides those arm joint
target topics. The R1 Lite startup guide documents arm EEF pose topics instead.

## Run

Start the R1 Lite ROS1 SDK first, then run:

```bash
python3 train_deploy_alignment/inference/galaxea/inference/galaxea_inference_openpi_temporal_smoothing.py \
  --host <policy_server_ip> \
  --port 8000 \
  --prompt "fold the garment"
```

If your R1 camera topics are raw `sensor_msgs/Image` instead of
`sensor_msgs/CompressedImage`, pass `--image_transport raw` and override the
three image topics.

If your policy does not control grippers or your R1 Lite build does not expose
gripper motor topics, pass `--disable_gripper_publish`.

To force the older arm joint-target fallback, pass
`--galaxea_control_mode motion_target`.
