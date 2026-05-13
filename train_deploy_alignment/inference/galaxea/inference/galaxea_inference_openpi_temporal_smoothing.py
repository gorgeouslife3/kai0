#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Galaxea R1 Lite / Stardust R1 ROS1 inference client with temporal smoothing.

This script keeps the OpenPI websocket payload path from the Agilex client and
replaces only the robot adapter:
  - RosOperator
  - get_frame
  - puppet_arm_publish

Defaults are aligned with the R1 Lite startup guide:
  - HDAS provides robot feedback and the low-level motor-control interface.
  - mobiman's SampleA relaxed-IK nodes provide EEF pose control, but this client
    executes OpenPI's 14-D joint action directly through HDAS motor-control.
"""

import argparse
import signal
import sys
import threading
import time
from collections import deque
from typing import Optional, Sequence, Tuple

import cv2
from geometry_msgs.msg import PoseStamped
import numpy as np
import rospy
import torch
from cv_bridge import CvBridge
from openpi_client import image_tools, websocket_client_policy
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_msgs.msg import Float32, Header


CAMERA_NAMES = ["cam_high", "cam_right_wrist", "cam_left_wrist"]

stream_buffer = None
observation_window = None

lang_embeddings = "fold the garment"

published_actions_history = []
observed_qpos_history = []
inferred_chunks = []
inferred_chunks_lock = threading.Lock()
shutdown_event = threading.Event()


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)


class StreamActionBuffer:
    """Action chunk buffer with latency trimming and boundary smoothing."""

    def __init__(self, max_chunks=10, decay_alpha=0.25, state_dim=14, smooth_method="temporal"):
        self.chunks = deque()
        self.max_chunks = max_chunks
        self.lock = threading.Lock()
        self.decay_alpha = float(decay_alpha)
        self.state_dim = state_dim
        self.smooth_method = smooth_method
        self.cur_chunk = deque()
        self.k = 0
        self.last_action = None

    def integrate_new_chunk(self, actions_chunk: np.ndarray, max_k: int, min_m: int = 8):
        with self.lock:
            if actions_chunk is None or len(actions_chunk) == 0:
                return

            max_k = max(0, int(max_k))
            min_m = max(1, int(min_m))
            drop_n = min(self.k, max_k)
            if drop_n >= len(actions_chunk):
                return

            new_chunk = [a.copy() for a in actions_chunk[drop_n:]]
            if len(self.cur_chunk) == 0 and self.last_action is not None:
                old_list = [np.asarray(self.last_action, dtype=float).copy() for _ in range(min_m)]
                self.last_action = None
            else:
                old_list = list(self.cur_chunk)
                if len(old_list) > 0 and len(old_list) < min_m:
                    tail = np.asarray(old_list[-1], dtype=float).copy()
                    old_list.extend([tail.copy() for _ in range(min_m - len(old_list))])
                elif len(old_list) == 0:
                    self.cur_chunk = deque(new_chunk, maxlen=None)
                    self.k = 0
                    return

            new_list = list(new_chunk)
            overlap_len = min(len(old_list), len(new_list))
            if overlap_len <= 0:
                self.cur_chunk = deque(new_list, maxlen=None)
                self.k = 0
                return

            if len(old_list) > len(new_list):
                old_list = old_list[: len(new_list)]
                overlap_len = len(new_list)

            if overlap_len == 1:
                w_old = np.array([1.0], dtype=float)
            else:
                w_old = np.linspace(1.0, 0.0, overlap_len, dtype=float)
            w_new = 1.0 - w_old

            smoothed = [
                (
                    w_old[i] * np.asarray(old_list[i], dtype=float)
                    + w_new[i] * np.asarray(new_list[i], dtype=float)
                )
                for i in range(overlap_len)
            ]
            combined = smoothed + new_list[overlap_len:]
            self.cur_chunk = deque([a.copy() for a in combined], maxlen=None)
            self.k = 0

    def pop_next_action(self):
        with self.lock:
            if len(self.cur_chunk) == 0:
                return None
            if len(self.cur_chunk) == 1:
                self.last_action = np.asarray(self.cur_chunk[0], dtype=float).copy()
            act = np.asarray(self.cur_chunk.popleft(), dtype=float)
            self.k += 1
            return act

    def clear(self):
        with self.lock:
            self.cur_chunk.clear()
            self.chunks.clear()
            self.last_action = None
            self.k = 0


def _on_sigint(signum, frame):
    try:
        shutdown_event.set()
    except Exception:
        pass
    try:
        rospy.signal_shutdown("SIGINT")
    except Exception:
        pass


def _stamp_to_sec(msg) -> float:
    try:
        return msg.header.stamp.to_sec()
    except Exception:
        return time.time()


def _clip(values: Sequence[float], lower: Optional[Sequence[float]], upper: Optional[Sequence[float]]):
    arr = np.asarray(values, dtype=float)
    if lower is not None:
        arr = np.maximum(arr, np.asarray(lower, dtype=float))
    if upper is not None:
        arr = np.minimum(arr, np.asarray(upper, dtype=float))
    return arr


def _ensure_len(values: Sequence[float], expected: int, name: str):
    if len(values) != expected:
        raise ValueError(f"{name} must have length {expected}, got {len(values)}")


def _joint_state(position: Sequence[float], velocity: Optional[Sequence[float]] = None) -> JointState:
    msg = JointState()
    msg.header = Header()
    msg.header.stamp = rospy.Time.now()
    msg.name = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    msg.position = [float(x) for x in position]
    if velocity is not None:
        msg.velocity = [float(x) for x in velocity]
    return msg


def _pose_stamped(values: Sequence[float], frame_id: str = "") -> PoseStamped:
    _ensure_len(values, 7, "pose values")
    msg = PoseStamped()
    msg.header = Header()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id
    msg.pose.position.x = float(values[0])
    msg.pose.position.y = float(values[1])
    msg.pose.position.z = float(values[2])
    msg.pose.orientation.x = float(values[3])
    msg.pose.orientation.y = float(values[4])
    msg.pose.orientation.z = float(values[5])
    msg.pose.orientation.w = float(values[6])
    return msg


def _decode_image(bridge: CvBridge, msg, image_transport: str):
    if image_transport == "compressed":
        return bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
    return bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")


def get_config(args):
    return {
        "episode_len": args.max_publish_step,
        "state_dim": 14,
        "chunk_size": args.chunk_size,
        "camera_names": CAMERA_NAMES,
    }


def get_ros_observation(args, ros_operator):
    rate = rospy.Rate(args.publish_rate)
    print_flag = True

    while not rospy.is_shutdown() and not shutdown_event.is_set():
        result = ros_operator.get_frame()
        if not result:
            if print_flag:
                print("sync fail when get_ros_observation")
                print_flag = False
            rate.sleep()
            continue

        print_flag = True
        img_front, img_left, img_right, puppet_arm_left, puppet_arm_right = result
        return img_front, img_left, img_right, puppet_arm_left, puppet_arm_right

    return None


def update_observation_window(args, config, ros_operator):
    def jpeg_mapping(img):
        img = cv2.imencode(".jpg", img)[1].tobytes()
        img = cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)
        return img

    global observation_window
    if observation_window is None:
        observation_window = deque(maxlen=2)
        observation_window.append(
            {
                "qpos": None,
                "images": {
                    config["camera_names"][0]: None,
                    config["camera_names"][1]: None,
                    config["camera_names"][2]: None,
                },
            }
        )

    obs = get_ros_observation(args, ros_operator)
    if obs is None:
        return

    img_front, img_left, img_right, puppet_arm_left, puppet_arm_right = obs
    img_front = jpeg_mapping(img_front)
    img_left = jpeg_mapping(img_left)
    img_right = jpeg_mapping(img_right)

    qpos = ros_operator.get_joint_positions(puppet_arm_left, puppet_arm_right)
    observation_window.append(
        {
            "qpos": qpos,
            "images": {
                config["camera_names"][0]: img_front,
                config["camera_names"][1]: img_right,
                config["camera_names"][2]: img_left,
            },
        }
    )
    observed_qpos_history.append(np.asarray(qpos, dtype=float).copy())


def inference_fn_non_blocking_fast(args, config, policy, ros_operator):
    global stream_buffer, observation_window, lang_embeddings
    rate = rospy.Rate(getattr(args, "inference_rate", 4))

    while not rospy.is_shutdown() and not shutdown_event.is_set():
        try:
            time1 = time.time()
            update_observation_window(args, config, ros_operator)
            print("Get Observation Time", time.time() - time1, "s")

            latest_obs = observation_window[-1]
            if latest_obs["qpos"] is None:
                rate.sleep()
                continue

            imgs = [
                latest_obs["images"][config["camera_names"][0]],
                latest_obs["images"][config["camera_names"][1]],
                latest_obs["images"][config["camera_names"][2]],
            ]
            imgs = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs]
            imgs = image_tools.resize_with_pad(np.array(imgs), 224, 224)
            proprio = latest_obs["qpos"]

            payload = {
                "state": proprio,
                "images": {
                    "top_head": imgs[0].transpose(2, 0, 1),
                    "hand_right": imgs[1].transpose(2, 0, 1),
                    "hand_left": imgs[2].transpose(2, 0, 1),
                },
                "prompt": lang_embeddings,
            }

            time1 = time.time()
            actions = policy.infer(payload)["actions"]
            print("Inference Time", time.time() - time1, "s")

            if actions is not None and len(actions) > 0:
                max_k = int(getattr(args, "latency_k", 0))
                min_m = int(getattr(args, "min_smooth_steps", 8))
                stream_buffer.integrate_new_chunk(actions, max_k=max_k, min_m=min_m)
                try:
                    step_now = len(published_actions_history)
                    with inferred_chunks_lock:
                        inferred_chunks.append(
                            {"start_step": int(step_now), "chunk": np.asarray(actions, dtype=float).copy()}
                        )
                except Exception:
                    pass
            elif actions is None:
                print("actions is None")
            else:
                print("len(actions) == 0")

            rate.sleep()
        except Exception as exc:
            rospy.logwarn(f"[inference_fn_non_blocking_fast] {exc}")
            try:
                if stream_buffer is not None:
                    stream_buffer.clear()
                rate.sleep()
            except Exception:
                time.sleep(0.001)


def start_inference_thread(args, config, policy, ros_operator):
    inference_thread = threading.Thread(
        target=inference_fn_non_blocking_fast,
        args=(args, config, policy, ros_operator),
    )
    inference_thread.daemon = True
    inference_thread.start()
    return inference_thread


class RosOperator:
    """Galaxea R1 ROS1 adapter.

    Action/state layout remains OpenPI's 14-D bimanual format:
      left arm:  [j1, j2, j3, j4, j5, j6, gripper]
      right arm: [j1, j2, j3, j4, j5, j6, gripper]
    """

    def __init__(self, args):
        self.args = args
        self.bridge = CvBridge()
        self.img_front_deque = deque(maxlen=args.max_queue_size)
        self.img_left_deque = deque(maxlen=args.max_queue_size)
        self.img_right_deque = deque(maxlen=args.max_queue_size)
        self.puppet_arm_left_deque = deque(maxlen=args.max_queue_size)
        self.puppet_arm_right_deque = deque(maxlen=args.max_queue_size)
        self.gripper_left_deque = deque(maxlen=args.max_queue_size)
        self.gripper_right_deque = deque(maxlen=args.max_queue_size)
        self.puppet_arm_publish_lock = threading.Lock()
        self.puppet_arm_publish_thread = None
        self.last_qpos = None
        self.last_qpos_lock = threading.Lock()

        self.arm_left_publisher = None
        self.arm_right_publisher = None
        self.gripper_left_publisher = None
        self.gripper_right_publisher = None
        self.initial_pose_left_publisher = None
        self.initial_pose_right_publisher = None
        self.direct_arm_left_publisher = None
        self.direct_arm_right_publisher = None
        self.direct_gripper_left_publisher = None
        self.direct_gripper_right_publisher = None
        self.DirectMotorControl = None

        self.init_ros()

    def init_ros(self):
        rospy.init_node("galaxea_openpi_temporal_smoothing", anonymous=True)

        image_msg_type = CompressedImage if self.args.image_transport == "compressed" else Image
        rospy.Subscriber(self.args.img_front_topic, image_msg_type, self.img_front_callback, queue_size=50, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_left_topic, image_msg_type, self.img_left_callback, queue_size=50, tcp_nodelay=True)
        rospy.Subscriber(self.args.img_right_topic, image_msg_type, self.img_right_callback, queue_size=50, tcp_nodelay=True)

        rospy.Subscriber(self.args.puppet_arm_left_topic, JointState, self.puppet_arm_left_callback, queue_size=200, tcp_nodelay=True)
        rospy.Subscriber(self.args.puppet_arm_right_topic, JointState, self.puppet_arm_right_callback, queue_size=200, tcp_nodelay=True)
        rospy.Subscriber(self.args.gripper_left_topic, JointState, self.gripper_left_callback, queue_size=200, tcp_nodelay=True)
        rospy.Subscriber(self.args.gripper_right_topic, JointState, self.gripper_right_callback, queue_size=200, tcp_nodelay=True)

        if self.args.initial_pose_mode == "eef_pose":
            self.initial_pose_left_publisher = rospy.Publisher(
                self.args.initial_left_pose_topic, PoseStamped, queue_size=10
            )
            self.initial_pose_right_publisher = rospy.Publisher(
                self.args.initial_right_pose_topic, PoseStamped, queue_size=10
            )

        if self.args.galaxea_control_mode == "motion_target":
            self._init_motion_target_publishers()

        if self.args.galaxea_control_mode == "direct_hdas":
            try:
                from hdas_msg.msg import motor_control

                self.DirectMotorControl = motor_control
                self.direct_arm_left_publisher = rospy.Publisher(
                    self.args.direct_arm_left_cmd_topic, motor_control, queue_size=10
                )
                self.direct_arm_right_publisher = rospy.Publisher(
                    self.args.direct_arm_right_cmd_topic, motor_control, queue_size=10
                )
                self.direct_gripper_left_publisher = rospy.Publisher(
                    self.args.direct_gripper_left_cmd_topic, motor_control, queue_size=10
                )
                self.direct_gripper_right_publisher = rospy.Publisher(
                    self.args.direct_gripper_right_cmd_topic, motor_control, queue_size=10
                )
            except Exception as exc:
                rospy.logwarn(f"hdas_msg.motor_control unavailable; fallback to motion_target mode: {exc}")
                self.args.galaxea_control_mode = "motion_target"
                self._init_motion_target_publishers()

    def _init_motion_target_publishers(self):
        rospy.logwarn(
            "motion_target mode assumes arm joint target topics exist. "
            "The R1 Lite startup guide documents EEF pose target topics instead; "
            "direct_hdas is the default for 14-D joint-action policies."
        )
        self.arm_left_publisher = rospy.Publisher(self.args.arm_left_cmd_topic, JointState, queue_size=10)
        self.arm_right_publisher = rospy.Publisher(self.args.arm_right_cmd_topic, JointState, queue_size=10)
        if not self.args.disable_gripper_publish:
            self.gripper_left_publisher = rospy.Publisher(self.args.gripper_left_cmd_topic, Float32, queue_size=10)
            self.gripper_right_publisher = rospy.Publisher(self.args.gripper_right_cmd_topic, Float32, queue_size=10)

    def img_front_callback(self, msg):
        self.img_front_deque.append(msg)

    def img_left_callback(self, msg):
        self.img_left_deque.append(msg)

    def img_right_callback(self, msg):
        self.img_right_deque.append(msg)

    def puppet_arm_left_callback(self, msg):
        self.puppet_arm_left_deque.append(msg)

    def puppet_arm_right_callback(self, msg):
        self.puppet_arm_right_deque.append(msg)

    def gripper_left_callback(self, msg):
        self.gripper_left_deque.append(msg)

    def gripper_right_callback(self, msg):
        self.gripper_right_deque.append(msg)

    def get_frame(self):
        if (
            len(self.img_left_deque) == 0
            or len(self.img_right_deque) == 0
            or len(self.img_front_deque) == 0
            or len(self.puppet_arm_left_deque) == 0
            or len(self.puppet_arm_right_deque) == 0
        ):
            return False

        latest_msgs = [
            self.img_left_deque[-1],
            self.img_right_deque[-1],
            self.img_front_deque[-1],
            self.puppet_arm_left_deque[-1],
            self.puppet_arm_right_deque[-1],
        ]
        frame_time = min(_stamp_to_sec(msg) for msg in latest_msgs)

        if self.img_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if self.img_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if self.img_front_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if self.puppet_arm_left_deque[-1].header.stamp.to_sec() < frame_time:
            return False
        if self.puppet_arm_right_deque[-1].header.stamp.to_sec() < frame_time:
            return False

        while len(self.img_left_deque) > 1 and _stamp_to_sec(self.img_left_deque[0]) < frame_time:
            self.img_left_deque.popleft()
        while len(self.img_right_deque) > 1 and _stamp_to_sec(self.img_right_deque[0]) < frame_time:
            self.img_right_deque.popleft()
        while len(self.img_front_deque) > 1 and _stamp_to_sec(self.img_front_deque[0]) < frame_time:
            self.img_front_deque.popleft()
        while len(self.puppet_arm_left_deque) > 1 and _stamp_to_sec(self.puppet_arm_left_deque[0]) < frame_time:
            self.puppet_arm_left_deque.popleft()
        while len(self.puppet_arm_right_deque) > 1 and _stamp_to_sec(self.puppet_arm_right_deque[0]) < frame_time:
            self.puppet_arm_right_deque.popleft()

        try:
            img_left = _decode_image(self.bridge, self.img_left_deque.popleft(), self.args.image_transport)
            img_right = _decode_image(self.bridge, self.img_right_deque.popleft(), self.args.image_transport)
            img_front = _decode_image(self.bridge, self.img_front_deque.popleft(), self.args.image_transport)
        except Exception as exc:
            rospy.logwarn(f"image decode failed: {exc}")
            return False

        puppet_arm_left = self.puppet_arm_left_deque.popleft()
        puppet_arm_right = self.puppet_arm_right_deque.popleft()
        return img_front, img_left, img_right, puppet_arm_left, puppet_arm_right

    def get_joint_positions(self, left_msg: JointState, right_msg: JointState) -> np.ndarray:
        left = self._compose_arm_state(left_msg, self.gripper_left_deque)
        right = self._compose_arm_state(right_msg, self.gripper_right_deque)
        qpos = np.asarray(left + right, dtype=float)
        with self.last_qpos_lock:
            self.last_qpos = qpos.copy()
        return qpos

    def _compose_arm_state(self, arm_msg: JointState, gripper_deque: deque):
        arm_pos = list(arm_msg.position)
        if len(arm_pos) >= 7 and not self.args.prefer_separate_gripper_feedback:
            return arm_pos[:7]

        if len(arm_pos) < 6:
            raise ValueError(f"R1 arm feedback needs at least 6 positions, got {len(arm_pos)}")

        gripper = self.args.default_gripper_state
        if len(arm_pos) >= 7:
            gripper = arm_pos[6]
        if len(gripper_deque) > 0 and len(gripper_deque[-1].position) > 0:
            gripper = gripper_deque[-1].position[0]
        return arm_pos[:6] + [float(gripper)]

    def puppet_arm_publish(self, left, right):
        left = np.asarray(left, dtype=float).copy()
        right = np.asarray(right, dtype=float).copy()
        _ensure_len(left, 7, "left action")
        _ensure_len(right, 7, "right action")

        left[:6] = _clip(left[:6], self.args.arm_joint_lower, self.args.arm_joint_upper)
        right[:6] = _clip(right[:6], self.args.arm_joint_lower, self.args.arm_joint_upper)
        left[6] = float(np.clip(left[6], self.args.gripper_min, self.args.gripper_max))
        right[6] = float(np.clip(right[6], self.args.gripper_min, self.args.gripper_max))

        if self.args.galaxea_control_mode == "direct_hdas":
            self._publish_direct_hdas(left, right)
            return

        self.arm_left_publisher.publish(_joint_state(left[:6], self.args.arm_velocity_limit))
        self.arm_right_publisher.publish(_joint_state(right[:6], self.args.arm_velocity_limit))
        if not self.args.disable_gripper_publish:
            self.gripper_left_publisher.publish(Float32(data=float(left[6])))
            self.gripper_right_publisher.publish(Float32(data=float(right[6])))

    def puppet_arm_publish_continuous(self, left, right):
        target = np.asarray(list(left) + list(right), dtype=float)
        _ensure_len(target, 14, "initial target action")
        rate = rospy.Rate(self.args.publish_rate)

        current = None
        while not rospy.is_shutdown() and not shutdown_event.is_set():
            if len(self.puppet_arm_left_deque) > 0 and len(self.puppet_arm_right_deque) > 0:
                try:
                    current = self.get_joint_positions(self.puppet_arm_left_deque[-1], self.puppet_arm_right_deque[-1])
                    break
                except Exception as exc:
                    rospy.logwarn(f"waiting current R1 qpos: {exc}")
            rate.sleep()

        if current is None:
            return False

        step_limit = np.asarray(list(self.args.arm_steps_length) + list(self.args.arm_steps_length), dtype=float)
        for step in range(self.args.max_initial_move_steps):
            diff = target - current
            if np.all(np.abs(diff) <= step_limit):
                current = target.copy()
                self.puppet_arm_publish(current[:7], current[7:])
                print("puppet_arm_publish_continuous: done")
                return True

            current += np.clip(diff, -step_limit, step_limit)
            self.puppet_arm_publish(current[:7], current[7:])
            if step % 20 == 0:
                print(f"puppet_arm_publish_continuous: {step}")
            rate.sleep()

        rospy.logwarn("initial continuous move reached max_initial_move_steps")
        return False

    def publish_initial_eef_pose(self):
        if self.initial_pose_left_publisher is None or self.initial_pose_right_publisher is None:
            raise RuntimeError("initial EEF pose publishers are not initialized")

        left_pose = np.asarray(self.args.initial_left_eef_pose, dtype=float)
        right_pose = np.asarray(self.args.initial_right_eef_pose, dtype=float)
        _ensure_len(left_pose, 7, "initial_left_eef_pose")
        _ensure_len(right_pose, 7, "initial_right_eef_pose")

        rate = rospy.Rate(self.args.initial_pose_rate)
        total_steps = max(1, int(self.args.initial_pose_duration * self.args.initial_pose_rate))
        for step in range(total_steps):
            if rospy.is_shutdown() or shutdown_event.is_set():
                return False
            self.initial_pose_left_publisher.publish(_pose_stamped(left_pose, self.args.initial_pose_frame_id))
            self.initial_pose_right_publisher.publish(_pose_stamped(right_pose, self.args.initial_pose_frame_id))
            if step % max(1, int(self.args.initial_pose_rate)) == 0:
                print(f"publish_initial_eef_pose: {step}/{total_steps}")
            rate.sleep()

        print("publish_initial_eef_pose: done")
        return True

    def _publish_direct_hdas(self, left, right):
        if self.DirectMotorControl is None:
            raise RuntimeError("direct_hdas selected but hdas_msg.motor_control is not loaded")

        left_arm = self._make_motor_control(left[:6], self.args.arm_velocity_limit, self.args.arm_effort_limit)
        right_arm = self._make_motor_control(right[:6], self.args.arm_velocity_limit, self.args.arm_effort_limit)
        self.direct_arm_left_publisher.publish(left_arm)
        self.direct_arm_right_publisher.publish(right_arm)

        if not self.args.disable_gripper_publish:
            left_gripper = self._make_motor_control(
                [left[6]], [self.args.gripper_velocity_limit], [self.args.gripper_effort_limit]
            )
            right_gripper = self._make_motor_control(
                [right[6]], [self.args.gripper_velocity_limit], [self.args.gripper_effort_limit]
            )
            self.direct_gripper_left_publisher.publish(left_gripper)
            self.direct_gripper_right_publisher.publish(right_gripper)

    def _make_motor_control(self, p_des, v_des, t_ff):
        msg = self.DirectMotorControl()
        if hasattr(msg, "header"):
            msg.header.stamp = rospy.Time.now()
        for field, value in (
            ("p_des", [float(x) for x in p_des]),
            ("v_des", [float(x) for x in v_des]),
            ("t_ff", [float(x) for x in t_ff]),
            ("kp", [float(x) for x in self.args.direct_kp[: len(p_des)]]),
            ("kd", [float(x) for x in self.args.direct_kd[: len(p_des)]]),
        ):
            if hasattr(msg, field):
                setattr(msg, field, value)
        if hasattr(msg, "mode"):
            msg.mode = int(self.args.direct_control_mode)
        return msg

    def stop(self):
        if self.puppet_arm_publish_thread is not None:
            self.puppet_arm_publish_thread.join(timeout=1.0)
            self.puppet_arm_publish_thread = None


def _build_payload_from_latest_obs(config):
    latest_obs = observation_window[-1]
    image_arrs = [
        latest_obs["images"][config["camera_names"][0]],
        latest_obs["images"][config["camera_names"][1]],
        latest_obs["images"][config["camera_names"][2]],
    ]
    image_arrs = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in image_arrs]
    image_arrs = image_tools.resize_with_pad(np.array(image_arrs), 224, 224)
    proprio = latest_obs["qpos"]
    return {
        "state": proprio,
        "images": {
            "top_head": image_arrs[0].transpose(2, 0, 1),
            "hand_right": image_arrs[1].transpose(2, 0, 1),
            "hand_left": image_arrs[2].transpose(2, 0, 1),
        },
        "prompt": lang_embeddings,
    }


def model_inference(args, config, ros_operator):
    global stream_buffer, lang_embeddings

    policy = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    print(f"Server metadata: {policy.get_server_metadata()}")

    if args.prompt:
        lang_embeddings = args.prompt

    if not args.skip_initial_pose:
        if args.initial_pose_mode == "eef_pose":
            ros_operator.publish_initial_eef_pose()
        else:
            left0 = np.asarray(args.initial_left, dtype=float)
            right0 = np.asarray(args.initial_right, dtype=float)
            ros_operator.puppet_arm_publish_continuous(left0, right0)
        input("Press Enter to start inference")

    try:
        update_observation_window(args, config, ros_operator)
        if observation_window is not None and observation_window[-1]["qpos"] is not None:
            _ = policy.infer(_build_payload_from_latest_obs(config))
            print("Warmup inference done.")
    except Exception as exc:
        rospy.logwarn(f"[startup_warmup] {exc}")

    stream_buffer = StreamActionBuffer(
        max_chunks=args.buffer_max_chunks,
        decay_alpha=args.exp_decay_alpha,
        state_dim=config["state_dim"],
        smooth_method="temporal",
    )
    inference_thread = start_inference_thread(args, config, policy, ros_operator)
    rate = rospy.Rate(args.publish_rate)
    empty_action_count = 0

    try:
        for step in range(config["episode_len"]):
            if rospy.is_shutdown() or shutdown_event.is_set():
                break

            act = stream_buffer.pop_next_action()
            if act is None:
                empty_action_count += 1
                if empty_action_count % 100 == 0:
                    print(f"[main] waiting for actions, empty_count={empty_action_count}")
                rate.sleep()
                continue

            empty_action_count = 0
            left_action = act[:7].copy()
            right_action = act[7:14].copy()
            ros_operator.puppet_arm_publish(left_action, right_action)
            published_actions_history.append(np.concatenate([left_action, right_action], axis=0).astype(float))

            if step % 50 == 0:
                print(f"Published Step {step}")
            rate.sleep()
    finally:
        shutdown_event.set()
        inference_thread.join(timeout=2.0)
        ros_operator.stop()


def get_arguments():
    parser = argparse.ArgumentParser(description="Galaxea R1 Lite OpenPI inference with temporal smoothing.")
    parser.add_argument("--max_publish_step", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prompt", type=str, default="")

    parser.add_argument("--image_transport", choices=["compressed", "raw"], default="compressed")
    parser.add_argument("--img_front_topic", type=str, default="/high_camera/camera/color/image_raw/compressed")
    parser.add_argument("--img_left_topic", type=str, default="/left_wrist_camera/camera/color/image_raw/compressed")
    parser.add_argument("--img_right_topic", type=str, default="/right_wrist_camera/camera/color/image_raw/compressed")

    parser.add_argument("--puppet_arm_left_topic", type=str, default="/hdas/feedback_arm_left")
    parser.add_argument("--puppet_arm_right_topic", type=str, default="/hdas/feedback_arm_right")
    parser.add_argument("--gripper_left_topic", type=str, default="/hdas/feedback_gripper_left")
    parser.add_argument("--gripper_right_topic", type=str, default="/hdas/feedback_gripper_right")
    parser.add_argument("--prefer_separate_gripper_feedback", action="store_true")
    parser.add_argument("--default_gripper_state", type=float, default=0.0)

    parser.add_argument("--galaxea_control_mode", choices=["motion_target", "direct_hdas"], default="direct_hdas")
    parser.add_argument("--arm_left_cmd_topic", type=str, default="/motion_target/target_joint_state_arm_left")
    parser.add_argument("--arm_right_cmd_topic", type=str, default="/motion_target/target_joint_state_arm_right")
    parser.add_argument("--gripper_left_cmd_topic", type=str, default="/motion_control/position_control_gripper_left")
    parser.add_argument("--gripper_right_cmd_topic", type=str, default="/motion_control/position_control_gripper_right")

    parser.add_argument("--direct_arm_left_cmd_topic", type=str, default="/motion_control/control_arm_left")
    parser.add_argument("--direct_arm_right_cmd_topic", type=str, default="/motion_control/control_arm_right")
    parser.add_argument("--direct_gripper_left_cmd_topic", type=str, default="/motion_control/control_gripper_left")
    parser.add_argument("--direct_gripper_right_cmd_topic", type=str, default="/motion_control/control_gripper_right")
    parser.add_argument("--disable_gripper_publish", action="store_true")
    parser.add_argument("--direct_control_mode", type=int, default=0)
    parser.add_argument("--direct_kp", nargs="+", type=float, default=[140.0, 200.0, 120.0, 20.0, 20.0, 20.0])
    parser.add_argument("--direct_kd", nargs="+", type=float, default=[10.0, 50.0, 5.0, 1.0, 1.0, 0.4])

    parser.add_argument("--publish_rate", type=int, default=30)
    parser.add_argument("--inference_rate", type=float, default=3.0)
    parser.add_argument("--chunk_size", type=int, default=50)
    parser.add_argument("--latency_k", type=int, default=8)
    parser.add_argument("--min_smooth_steps", type=int, default=8)
    parser.add_argument("--buffer_max_chunks", type=int, default=10)
    parser.add_argument("--exp_decay_alpha", type=float, default=0.25)
    parser.add_argument("--max_queue_size", type=int, default=2000)

    parser.add_argument("--arm_steps_length", nargs=7, type=float, default=[0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 1.0])
    parser.add_argument("--arm_velocity_limit", nargs=6, type=float, default=[3.0, 3.0, 3.0, 5.0, 5.0, 5.0])
    parser.add_argument("--arm_effort_limit", nargs=6, type=float, default=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    parser.add_argument("--arm_joint_lower", nargs=6, type=float, default=None)
    parser.add_argument("--arm_joint_upper", nargs=6, type=float, default=None)
    parser.add_argument("--gripper_min", type=float, default=0.0)
    parser.add_argument("--gripper_max", type=float, default=100.0)
    parser.add_argument("--gripper_velocity_limit", type=float, default=1.0)
    parser.add_argument("--gripper_effort_limit", type=float, default=0.0)

    parser.add_argument("--initial_left", nargs=7, type=float, default=[0.0, 0.3, -0.3, 0.0, 0.2, 0.0, 80.0])
    parser.add_argument("--initial_right", nargs=7, type=float, default=[0.0, 0.3, -0.3, 0.0, 0.2, 0.0, 80.0])
    parser.add_argument("--initial_pose_mode", choices=["eef_pose", "joint"], default="eef_pose")
    parser.add_argument("--initial_left_pose_topic", type=str, default="/motion_target/target_pose_arm_left")
    parser.add_argument("--initial_right_pose_topic", type=str, default="/motion_target/target_pose_arm_right")
    parser.add_argument("--initial_left_eef_pose", nargs=7, type=float, default=[0.0, 0.0, 0.3, 0.7, 0.0, 0.0, -0.7])
    parser.add_argument("--initial_right_eef_pose", nargs=7, type=float, default=[0.0, 0.0, 0.3, 0.7, 0.0, 0.0, 0.7])
    parser.add_argument("--initial_pose_duration", type=float, default=5.0)
    parser.add_argument("--initial_pose_rate", type=float, default=10.0)
    parser.add_argument("--initial_pose_frame_id", type=str, default="")
    parser.add_argument("--skip_initial_pose", action="store_true")
    parser.add_argument("--max_initial_move_steps", type=int, default=1000)

    return parser.parse_args()


def main():
    args = get_arguments()
    if args.seed is not None:
        set_seed(args.seed)

    signal.signal(signal.SIGINT, _on_sigint)
    ros_operator = RosOperator(args)
    config = get_config(args)

    try:
        model_inference(args, config, ros_operator)
    except KeyboardInterrupt:
        shutdown_event.set()
    except Exception as exc:
        rospy.logerr(f"Galaxea inference failed: {exc}")
        raise
    finally:
        shutdown_event.set()
        try:
            ros_operator.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
