#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Galaxea R1 HDAS drag-teach data collection client.

Records teleoperation demonstrations via HDAS direct teaching:
  - Human drags the robot arms in teach mode
  - Actions = current joint positions (7-D left + 7-D right = 14-D)
  - 3 camera views (head, left wrist, right wrist)
  - Saves HDF5 + per-camera MP4 videos

Usage:
  python collect_r1_demo.py --config config_client.yaml

Keyboard controls:
  Space  — start / stop recording episode
  s      — save current episode
  q      — quit
"""

import argparse
import collections
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import av
import cv2
import dm_env
import h5py
import numpy as np
import rospy
import yaml
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from pynput import keyboard
from sensor_msgs.msg import CompressedImage, Image, JointState

logging.getLogger("libav").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Camera name mapping — kept consistent with training (cam_high / cam_left_wrist / cam_right_wrist)
# The OpenPI payload uses: top_head / hand_left / hand_right
# ---------------------------------------------------------------------------
CAMERA_NAMES = ["cam_high", "cam_left_wrist", "cam_right_wrist"]

# ---------------------------------------------------------------------------
# Video encoding (same as dagger/agilex/collect_data.py)
# ---------------------------------------------------------------------------

def encode_video_frames(
    images: np.ndarray,
    dst: Path,
    fps: int,
    vcodec: str = "libx264",
    pix_fmt: str = "yuv420p",
    g: int = 2,
    crf: int = 23,
    fast_decode: int = 0,
    log_level: int = av.logging.ERROR,
    overwrite: bool = False,
):
    if vcodec not in {"h264", "hevc", "libx264", "libx265", "libsvtav1"}:
        raise ValueError(f"Unsupported codec {vcodec}")
    video_path = Path(dst)
    video_path.parent.mkdir(parents=True, exist_ok=overwrite)
    if vcodec in {"libsvtav1", "hevc", "libx265"} and pix_fmt == "yuv444p":
        pix_fmt = "yuv420p"
    h, w, _ = images[0].shape
    options = {}
    for k, v in {"g": g, "crf": crf}.items():
        if v is not None:
            options[k] = str(v)
    if fast_decode:
        key = "svtav1-params" if vcodec == "libsvtav1" else "tune"
        options[key] = f"fast-decode={fast_decode}" if vcodec == "libsvtav1" else "fastdecode"
    if log_level is not None:
        logging.getLogger("libav").setLevel(log_level)
    with av.open(str(video_path), "w") as out:
        stream = out.add_stream(vcodec, fps, options=options)
        stream.pix_fmt, stream.width, stream.height = pix_fmt, w, h
        for i, img in enumerate(images):
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                out.mux(pkt)
            if (i + 1) % 200 == 0:
                print(f"  Encoding video frame {i+1}/{len(images)}")
        for pkt in stream.encode():
            out.mux(pkt)
    if log_level is not None:
        av.logging.restore_default_callback()
    if not video_path.exists():
        raise OSError(f"Video encoding failed: {video_path}")


# ---------------------------------------------------------------------------
# HDF5 save (matches format expected by data_augment/convert_h5_lerobot.py)
# ---------------------------------------------------------------------------

def save_episode_hdf5(
    dataset_path: str,
    timesteps: list,
    actions: list,
    camera_names: list,
    video_images: Dict[str, list],
    export_video: bool = True,
    video_fps: int = 30,
    video_codec: str = "libx264",
    video_quality: int = 23,
):
    """Save one episode as HDF5 + optional per-camera MP4 videos."""
    data_size = len(actions)
    if data_size == 0:
        print("No data to save.")
        return False

    data_dict = {
        "/observations/qpos": [],
        "/observations/qvel": [],
        "/observations/effort": [],
        "/action": [],
        "/base_action": [],
    }

    for i in range(data_size):
        ts = timesteps[i]
        action = actions[i]
        for k in ("qpos", "qvel", "effort"):
            data_dict[f"/observations/{k}"].append(ts.observation[k])
        data_dict["/action"].append(action)
        data_dict["/base_action"].append(ts.observation.get("base_vel", [0.0, 0.0]))

    t0 = time.time()
    hdf5_path = dataset_path + ".hdf5"
    with h5py.File(hdf5_path, "w", rdcc_nbytes=1024**2 * 2) as root:
        root.attrs["sim"] = False
        root.attrs["compress"] = False
        obs = root.create_group("observations")
        for k in ("qpos", "qvel", "effort"):
            obs.create_dataset(k, (data_size, 14))
        root.create_dataset("action", (data_size, 14))
        root.create_dataset("base_action", (data_size, 2))
        for name, arr in data_dict.items():
            root[name][...] = arr
    print(f"HDF5 saved ({data_size} frames, {time.time() - t0:.1f}s): {hdf5_path}")

    if export_video and data_size:
        print("Exporting videos...")
        video_dir = os.path.join(os.path.dirname(dataset_path), "video")
        os.makedirs(video_dir, exist_ok=True)
        for cam in camera_names:
            if not video_images.get(cam):
                continue
            cam_dir = os.path.join(video_dir, cam)
            os.makedirs(cam_dir, exist_ok=True)
            ep_idx = os.path.basename(dataset_path).split("_")[-1]
            video_path = os.path.join(cam_dir, f"episode_{ep_idx}.mp4")
            try:
                encode_video_frames(
                    np.asarray(video_images[cam]),
                    Path(video_path),
                    fps=video_fps,
                    vcodec=video_codec,
                    crf=video_quality,
                    overwrite=True,
                )
                print(f"  Video saved: {video_path}")
            except Exception as exc:
                print(f"  Video export failed for {cam}: {exc}")
        print(f"Video export done ({time.time() - t0:.1f}s total)")

    return True


# ---------------------------------------------------------------------------
# R1 Collect Operator
# ---------------------------------------------------------------------------

class R1CollectOperator:
    """ROS1 subscriber + time-synced frame getter for Galaxea R1."""

    def __init__(self, config: dict):
        self.config = config
        self.bridge = CvBridge()
        self.stop_flag = False
        self._init_deques()
        self._init_ros()

    def _init_deques(self):
        self.img_front_deque = deque()
        self.img_left_deque = deque()
        self.img_right_deque = deque()
        self.arm_left_deque = deque()
        self.arm_right_deque = deque()
        self.gripper_left_deque = deque()
        self.gripper_right_deque = deque()
        self.robot_base_deque = deque()

    def _init_ros(self):
        rospy.init_node("r1_collect_demo", anonymous=True)

        rospy_config = self.config.get("ros", {})
        image_type = CompressedImage if rospy_config.get("image_transport", "compressed") == "compressed" else Image
        max_queue = rospy_config.get("max_queue_size", 2000)

        topics = rospy_config.get("topics", {})
        self.img_front_topic = topics.get("img_front", "/hdas/camera_head/left_raw/image_raw_color/compressed")
        self.img_left_topic = topics.get("img_left", "/hdas/camera_wrist_left/color/image_raw/compressed")
        self.img_right_topic = topics.get("img_right", "/hdas/camera_wrist_right/color/image_raw/compressed")
        self.arm_left_fb_topic = topics.get("arm_left_feedback", "/hdas/feedback_arm_left")
        self.arm_right_fb_topic = topics.get("arm_right_feedback", "/hdas/feedback_arm_right")
        self.gripper_left_fb_topic = topics.get("gripper_left_feedback", "/hdas/feedback_gripper_left")
        self.gripper_right_fb_topic = topics.get("gripper_right_feedback", "/hdas/feedback_gripper_right")
        self.use_robot_base = rospy_config.get("use_robot_base", False)
        self.robot_base_topic = topics.get("robot_base", "/odom_raw")

        rospy.Subscriber(self.img_front_topic, image_type, self._img_front_cb, queue_size=max_queue, tcp_nodelay=True)
        rospy.Subscriber(self.img_left_topic, image_type, self._img_left_cb, queue_size=max_queue, tcp_nodelay=True)
        rospy.Subscriber(self.img_right_topic, image_type, self._img_right_cb, queue_size=max_queue, tcp_nodelay=True)
        rospy.Subscriber(self.arm_left_fb_topic, JointState, self._arm_left_cb, queue_size=max_queue, tcp_nodelay=True)
        rospy.Subscriber(self.arm_right_fb_topic, JointState, self._arm_right_cb, queue_size=max_queue, tcp_nodelay=True)
        rospy.Subscriber(self.gripper_left_fb_topic, JointState, self._gripper_left_cb, queue_size=max_queue, tcp_nodelay=True)
        rospy.Subscriber(self.gripper_right_fb_topic, JointState, self._gripper_right_cb, queue_size=max_queue, tcp_nodelay=True)
        if self.use_robot_base:
            rospy.Subscriber(self.robot_base_topic, Odometry, self._robot_base_cb, queue_size=max_queue, tcp_nodelay=True)

    # Callbacks -----------------------------------------------------------

    def _img_front_cb(self, msg):
        if len(self.img_front_deque) >= 2000:
            self.img_front_deque.popleft()
        self.img_front_deque.append(msg)

    def _img_left_cb(self, msg):
        if len(self.img_left_deque) >= 2000:
            self.img_left_deque.popleft()
        self.img_left_deque.append(msg)

    def _img_right_cb(self, msg):
        if len(self.img_right_deque) >= 2000:
            self.img_right_deque.popleft()
        self.img_right_deque.append(msg)

    def _arm_left_cb(self, msg):
        if len(self.arm_left_deque) >= 2000:
            self.arm_left_deque.popleft()
        self.arm_left_deque.append(msg)

    def _arm_right_cb(self, msg):
        if len(self.arm_right_deque) >= 2000:
            self.arm_right_deque.popleft()
        self.arm_right_deque.append(msg)

    def _gripper_left_cb(self, msg):
        if len(self.gripper_left_deque) >= 2000:
            self.gripper_left_deque.popleft()
        self.gripper_left_deque.append(msg)

    def _gripper_right_cb(self, msg):
        if len(self.gripper_right_deque) >= 2000:
            self.gripper_right_deque.popleft()
        self.gripper_right_deque.append(msg)

    def _robot_base_cb(self, msg):
        if len(self.robot_base_deque) >= 2000:
            self.robot_base_deque.popleft()
        self.robot_base_deque.append(msg)

    # Image decode helper ------------------------------------------------

    def _decode(self, msg):
        image_transport = self.config.get("ros", {}).get("image_transport", "compressed")
        if image_transport == "compressed":
            return self.bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        return self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    # Gripper reading ----------------------------------------------------

    def _get_gripper(self, arm_positions: list, gripper_deque: deque) -> float:
        """Get gripper value: prefer separate HDAS gripper feedback, fallback to arm pos[6]."""
        if len(arm_positions) >= 7:
            gripper = float(arm_positions[6])
        else:
            gripper = 0.0
        if len(gripper_deque) > 0 and len(gripper_deque[-1].position) > 0:
            gripper = float(gripper_deque[-1].position[0])
        return gripper

    # Time-synced frame getter -------------------------------------------

    def get_synced_frame(self) -> Optional[Tuple]:
        """Get a time-synchronised observation frame across all sensors.

        Returns None if not all sensors have fresh data.
        """
        dqs = [
            self.img_front_deque,
            self.img_left_deque,
            self.img_right_deque,
            self.arm_left_deque,
            self.arm_right_deque,
            self.gripper_left_deque,
            self.gripper_right_deque,
        ]
        if self.use_robot_base:
            dqs.append(self.robot_base_deque)

        for dq in dqs:
            if len(dq) == 0:
                return None

        def _ts_sec(msg):
            try:
                return msg.header.stamp.to_sec()
            except Exception:
                return time.time()

        frame_time = min(_ts_sec(dq[-1]) for dq in dqs)

        for dq in dqs:
            if _ts_sec(dq[-1]) < frame_time:
                return None

        def _pop(dq):
            while len(dq) > 1 and _ts_sec(dq[0]) < frame_time:
                dq.popleft()
            return dq.popleft()

        try:
            img_front = self._decode(_pop(self.img_front_deque))
            img_left = self._decode(_pop(self.img_left_deque))
            img_right = self._decode(_pop(self.img_right_deque))
            arm_left = _pop(self.arm_left_deque)
            arm_right = _pop(self.arm_right_deque)
            gripper_left = _pop(self.gripper_left_deque)
            gripper_right = _pop(self.gripper_right_deque)
            robot_base = _pop(self.robot_base_deque) if self.use_robot_base else None
            return (img_front, img_left, img_right, arm_left, arm_right, gripper_left, gripper_right, robot_base)
        except Exception as exc:
            rospy.logwarn(f"get_synced_frame error: {exc}")
            return None

    # Keyboard listener (background thread) -------------------------------

    def _keyboard_listener(self):
        def on_press(key):
            try:
                if key == keyboard.Key.space:
                    self.stop_flag = True
                    print("\n>>> Space pressed — stopping recording...")
                    return False
            except Exception:
                pass

        with keyboard.Listener(on_press=on_press) as listener:
            listener.join()

    # Main collection loop ------------------------------------------------

    def collect_episode(self) -> Tuple[list, list, Dict[str, list]]:
        """Run one collection episode. Returns (timesteps, actions, video_images)."""
        timesteps = []
        actions = []
        video_images = {cam: [] for cam in CAMERA_NAMES}
        self.stop_flag = False

        frame_rate = self.config.get("collection", {}).get("frame_rate", 30)
        max_timesteps = self.config.get("collection", {}).get("max_timesteps", 100000)
        rate = rospy.Rate(frame_rate)

        print("\n" + "=" * 60)
        print("RECORDING — drag the robot arms to demonstrate the task.")
        print("Press Space to stop recording.")
        print("=" * 60 + "\n")

        # Start keyboard listener
        kb_thread = threading.Thread(target=self._keyboard_listener, daemon=True)
        kb_thread.start()

        count = 0
        # Staleness detection
        last_qpos = None
        unchanged_count = 0
        UNCHANGED_WARN = 100
        prefer_separate_gripper = self.config.get("ros", {}).get("prefer_separate_gripper_feedback", True)

        while (count < max_timesteps) and not rospy.is_shutdown() and not self.stop_flag:
            result = self.get_synced_frame()
            if result is None:
                rate.sleep()
                continue

            count += 1
            (img_front, img_left, img_right,
             arm_left, arm_right,
             gripper_left, gripper_right,
             robot_base) = result

            # Build 14-D qpos [left_6 + left_gripper, right_6 + right_gripper]
            left_pos = list(arm_left.position)
            right_pos = list(arm_right.position)

            if prefer_separate_gripper:
                left_gripper = float(gripper_left.position[0]) if len(gripper_left.position) > 0 else (left_pos[6] if len(left_pos) >= 7 else 0.0)
                right_gripper = float(gripper_right.position[0]) if len(gripper_right.position) > 0 else (right_pos[6] if len(right_pos) >= 7 else 0.0)
                left_state = left_pos[:6] + [left_gripper]
                right_state = right_pos[:6] + [right_gripper]
            else:
                left_state = left_pos[:7] if len(left_pos) >= 7 else left_pos[:6] + [0.0]
                right_state = right_pos[:7] if len(right_pos) >= 7 else right_pos[:6] + [0.0]

            qpos = np.asarray(left_state + right_state, dtype=float)
            qvel = np.asarray(
                list(arm_left.velocity[:6]) + [0.0] + list(arm_right.velocity[:6]) + [0.0],
                dtype=float,
            )
            effort = np.asarray(
                list(arm_left.effort[:6]) + [0.0] + list(arm_right.effort[:6]) + [0.0],
                dtype=float,
            )

            # JPEG mapping for image consistency with training
            def jpeg_map(img):
                img = cv2.imencode(".jpg", img)[1].tobytes()
                return cv2.imdecode(np.frombuffer(img, np.uint8), cv2.IMREAD_COLOR)

            img_front_jpg = jpeg_map(img_front)
            img_left_jpg = jpeg_map(img_left)
            img_right_jpg = jpeg_map(img_right)

            image_dict = {
                CAMERA_NAMES[0]: img_front_jpg,   # cam_high
                CAMERA_NAMES[1]: img_left_jpg,    # cam_left_wrist
                CAMERA_NAMES[2]: img_right_jpg,   # cam_right_wrist
            }

            obs = collections.OrderedDict()
            obs["images"] = image_dict
            obs["qpos"] = qpos
            obs["qvel"] = qvel
            obs["effort"] = effort
            if self.use_robot_base and robot_base is not None:
                obs["base_vel"] = [robot_base.twist.twist.linear.x, robot_base.twist.twist.angular.z]
            else:
                obs["base_vel"] = [0.0, 0.0]

            # Staleness warning
            if last_qpos is not None and np.array_equal(qpos, last_qpos):
                unchanged_count += 1
            else:
                unchanged_count = 0
            if unchanged_count >= UNCHANGED_WARN:
                print(f"Warning: joint positions unchanged for {unchanged_count} frames — is the robot still being moved?")
            last_qpos = qpos.copy()

            # First frame → dm_env StepType.FIRST
            if count == 1:
                timesteps.append(dm_env.TimeStep(dm_env.StepType.FIRST, None, None, obs))
                continue

            timesteps.append(dm_env.TimeStep(dm_env.StepType.MID, None, None, obs))
            # Action = current joint positions (drag-teach paradigm)
            actions.append(qpos.copy())

            # Accumulate video frames (convert BGR to RGB for video encoding)
            for cam_name, img_bgr in [
                (CAMERA_NAMES[0], img_front),
                (CAMERA_NAMES[1], img_left),
                (CAMERA_NAMES[2], img_right),
            ]:
                rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                video_images[cam_name].append(rgb)

            if count % 50 == 0:
                print(f"  Frames recorded: {count}")

            rate.sleep()

        print(f"\n>>> Recording stopped. {len(actions)} frames captured.")
        return timesteps, actions, video_images


# ---------------------------------------------------------------------------
# Upload helper
# ---------------------------------------------------------------------------

def upload_to_server(config: dict, dataset_name: str):
    """Run the upload script to rsync data to the 5090 server."""
    server = config.get("server", {})
    upload_script = server.get("upload_script", None)
    if upload_script and os.path.exists(upload_script):
        print(f"\nUploading to server: {server.get('host', 'unknown')}")
        try:
            subprocess.run(["bash", upload_script, dataset_name], check=False)
        except Exception as exc:
            print(f"Upload script failed: {exc}")
    else:
        print("\nUpload script not configured or not found. Skipping upload.")
        print(f"To upload manually: rsync -avzP {config['collection']['save_dir']}/ {server.get('user', 'nvidia')}@{server.get('host', '192.168.1.100')}:{server.get('data_dir', '~/r1_data')}/")


# ---------------------------------------------------------------------------
# argparse + main
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_args():
    parser = argparse.ArgumentParser(description="Galaxea R1 HDAS drag-teach data collection client")
    parser.add_argument("--config", type=str, default="config_client.yaml", help="Path to YAML config file")
    parser.add_argument("--task", type=str, default=None, help="Task/prompt string (overrides config)")
    parser.add_argument("--episode", type=int, default=None, help="Starting episode index (overrides config)")
    return parser.parse_args()


def main():
    args = get_args()

    # Load config
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.config)
    if not os.path.exists(config_path):
        config_path = args.config
    if not os.path.exists(config_path):
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    config = load_config(config_path)

    # Task name / prompt
    task_name = args.task or config.get("task", {}).get("name", "r1_demo")
    task_prompt = config.get("task", {}).get("prompt", "")

    # Episode index
    episode_idx = args.episode if args.episode is not None else config.get("collection", {}).get("start_episode", 0)

    # Save directory setup
    save_base = config.get("collection", {}).get("save_dir", "/home/nvidia/r1_data")
    dataset_dir = os.path.join(save_base, task_name)
    os.makedirs(dataset_dir, exist_ok=True)

    # Find next episode index
    existing = [f for f in os.listdir(dataset_dir) if f.startswith("episode_") and f.endswith(".hdf5")]
    if existing:
        indices = []
        for f in existing:
            try:
                indices.append(int(f.split("_")[1].split(".")[0]))
            except (IndexError, ValueError):
                pass
        next_idx = max(indices) + 1 if indices else episode_idx
    else:
        next_idx = episode_idx

    print("=" * 60)
    print("Galaxea R1 Data Collection Client")
    print("=" * 60)
    print(f"  Task:           {task_name}")
    print(f"  Prompt:         {task_prompt or '(none)'}")
    print(f"  Save directory: {dataset_dir}")
    print(f"  Next episode:   {next_idx}")
    print(f"  Cameras:        {CAMERA_NAMES}")
    print(f"  Server host:    {config.get('server', {}).get('host', 'not configured')}")
    print("=" * 60)

    export_video = config.get("collection", {}).get("export_video", True)
    video_fps = config.get("collection", {}).get("video_fps", 30)
    video_codec = config.get("collection", {}).get("video_codec", "libx264")
    video_quality = config.get("collection", {}).get("video_quality", 23)
    auto_upload = config.get("server", {}).get("auto_upload", False)

    # Init ROS operator
    operator = R1CollectOperator(config)

    print("\nControls:")
    print("  Space — start / stop recording")
    print("  s     — save episode")
    print("  q     — quit")
    print("\nWaiting for keyboard input...\n")

    # Keyboard event handling (main thread)
    from pynput import keyboard as kb

    save_requested = threading.Event()
    quit_requested = threading.Event()

    def on_press(key):
        try:
            if key == kb.Key.space:
                pass  # Space triggers collection via operator.stop_flag
            elif hasattr(key, "char"):
                if key.char == "s":
                    save_requested.set()
                elif key.char == "q":
                    quit_requested.set()
                    return False
        except Exception:
            pass

    listener = kb.Listener(on_press=on_press)
    listener.start()

    try:
        while not rospy.is_shutdown() and not quit_requested.is_set():
            print("\nPress Space to START recording a new episode...")
            # Wait for Space via pynput
            space_pressed = threading.Event()

            def _on_space(key):
                if key == kb.Key.space:
                    space_pressed.set()
                    return False

            space_listener = kb.Listener(on_press=_on_space)
            space_listener.start()
            while not space_pressed.is_set() and not quit_requested.is_set() and not rospy.is_shutdown():
                time.sleep(0.1)
            space_listener.stop()

            if quit_requested.is_set() or rospy.is_shutdown():
                break
            if save_requested.is_set():
                save_requested.clear()
                print("No episode to save. Start recording first.")
                continue

            # Collect one episode
            timesteps, actions, video_images = operator.collect_episode()

            if len(actions) == 0:
                print("No frames captured — skipping save.")
                continue

            # Save
            dataset_path = os.path.join(dataset_dir, f"episode_{next_idx}")
            save_episode_hdf5(
                dataset_path=dataset_path,
                timesteps=timesteps,
                actions=actions,
                camera_names=CAMERA_NAMES,
                video_images=video_images,
                export_video=export_video,
                video_fps=video_fps,
                video_codec=video_codec,
                video_quality=video_quality,
            )

            print(f"\nEpisode {next_idx} saved: {dataset_path}.hdf5")
            next_idx += 1

            # Auto upload
            if auto_upload:
                upload_to_server(config, task_name)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        listener.stop()
        print("Collection client shutdown.")


if __name__ == "__main__":
    main()
