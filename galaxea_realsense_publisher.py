#!/usr/bin/env python3
"""Publish three RealSense RGB streams with pyrealsense2.

This node intentionally avoids the realsense2_camera ROS nodelet stack. It opens
the cameras directly through the official librealsense Python SDK and publishes
RGB frames on the topic names used by the Galaxea OpenPI inference client.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import time
from dataclasses import dataclass

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from sensor_msgs.msg import Image
from std_msgs.msg import Header


CAMERAS = {
    "left_wrist_camera": "333422301212",
    "right_wrist_camera": "346522071650",
    "high_camera": "347622072588",
}

SERIAL_ALIASES = {
    # RealSense V4L2 devices expose ASIC serials through udev, while librealsense
    # exposes camera serial numbers. Keep both so either identifier works.
    "333422301212": "412243062795",
    "346522071650": "254343062355",
    "347622072588": "254343062626",
}


def _get_rs():
    import pyrealsense2 as rs

    return rs


@dataclass
class CameraPublisher:
    name: str
    serial: str
    width: int
    height: int
    fps: int
    publish_raw: bool
    publish_compressed: bool
    jpeg_quality: int
    retry_delay: float

    def __post_init__(self):
        self.pipeline = None
        self.raw_pub = None
        self.compressed_pub = None
        self.frames_published = 0
        self.last_start_attempt = 0.0

    @property
    def color_topic(self) -> str:
        return f"/{self.name}/camera/color/image_raw"

    @property
    def compressed_topic(self) -> str:
        return f"{self.color_topic}/compressed"

    def init_publishers(self):
        if self.publish_raw:
            self.raw_pub = rospy.Publisher(self.color_topic, Image, queue_size=2)
        if self.publish_compressed:
            self.compressed_pub = rospy.Publisher(self.compressed_topic, CompressedImage, queue_size=2)

    def stop(self):
        self._stop_pipeline()

    def start_pipeline(self):
        rs = _get_rs()
        now = time.time()
        if self.pipeline is not None:
            return True
        if now - self.last_start_attempt < self.retry_delay:
            return False
        self.last_start_attempt = now

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        try:
            profile = pipeline.start(config)
            device = profile.get_device()
            rospy.loginfo(
                "[%s] RealSense started: serial=%s, device=%s, topic=%s",
                self.name,
                self.serial,
                device.get_info(rs.camera_info.name),
                self.compressed_topic if self.publish_compressed else self.color_topic,
            )
            self.pipeline = pipeline
            return True
        except Exception as exc:
            rospy.logwarn("[%s] RealSense start failed: %s", self.name, exc)
            try:
                pipeline.stop()
            except Exception:
                pass
            return False

    def _stop_pipeline(self):
        if self.pipeline is None:
            return
        try:
            self.pipeline.stop()
        except Exception as exc:
            rospy.logwarn("[%s] pipeline.stop failed: %s", self.name, exc)
        finally:
            self.pipeline = None

    def poll_once(self):
        if self.pipeline is None and not self.start_pipeline():
            return
        try:
            frames = self.pipeline.poll_for_frames()
            if not frames:
                return
            color_frame = frames.get_color_frame()
            if not color_frame:
                rospy.logwarn_throttle(2.0, "[%s] no color frame", self.name)
                return

            bgr = np.asanyarray(color_frame.get_data()).copy()
            stamp = rospy.Time.now()
            self._publish_frame(bgr, stamp)
            self.frames_published += 1
        except Exception as exc:
            rospy.logwarn("[%s] RealSense poll failed: %s", self.name, exc)
            self._stop_pipeline()

    def _publish_frame(self, bgr: np.ndarray, stamp: rospy.Time):
        header = Header()
        header.stamp = stamp
        header.frame_id = f"{self.name}_color_optical_frame"

        if self.raw_pub is not None:
            raw = Image()
            raw.header = header
            raw.height = int(bgr.shape[0])
            raw.width = int(bgr.shape[1])
            raw.encoding = "bgr8"
            raw.is_bigendian = False
            raw.step = int(bgr.shape[1] * bgr.shape[2])
            raw.data = bgr.tobytes()
            self.raw_pub.publish(raw)

        if self.compressed_pub is not None:
            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                rospy.logwarn_throttle(2.0, "[%s] jpeg encode failed", self.name)
                return

            msg = CompressedImage()
            msg.header = header
            msg.format = "jpeg"
            msg.data = encoded.tobytes()
            self.compressed_pub.publish(msg)


def list_devices():
    rs = _get_rs()
    ctx = rs.context()
    devices = []
    for dev in ctx.query_devices():
        try:
            devices.append(
                {
                    "name": dev.get_info(rs.camera_info.name),
                    "serial": dev.get_info(rs.camera_info.serial_number),
                    "usb": dev.get_info(rs.camera_info.usb_type_descriptor),
                }
            )
        except Exception as exc:
            devices.append({"error": str(exc)})
    return devices


def _udev_properties(video_device: str) -> dict[str, str]:
    result = subprocess.run(
        ["udevadm", "info", "--query=property", f"--name={video_device}"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    props = {}
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        props[key] = value
    return props


def list_v4l2_devices():
    devices = []
    for name in sorted(os.listdir("/dev")):
        if not name.startswith("video"):
            continue
        path = f"/dev/{name}"
        props = _udev_properties(path)
        if "RealSense" not in props.get("ID_MODEL", ""):
            continue
        devices.append(
            {
                "dev": path,
                "model": props.get("ID_MODEL", ""),
                "serial": props.get("ID_SERIAL_SHORT", ""),
                "path": props.get("ID_PATH", ""),
                "caps": props.get("ID_V4L_CAPABILITIES", ""),
            }
        )
    return devices


def find_v4l2_color_device(serial: str) -> str:
    serial_candidates = {serial, SERIAL_ALIASES.get(serial, serial)}
    matches = []
    for dev in list_v4l2_devices():
        if dev["serial"] not in serial_candidates:
            continue
        if ":capture:" not in dev["caps"]:
            continue
        matches.append(dev)

    # RealSense RGB nodes are exposed on USB interface 1.3. Depth/infra streams
    # are usually 1.0. Prefer the color interface when udev exposes it.
    matches.sort(key=lambda item: (":1.3" not in item["path"], item["dev"]))
    for dev in matches:
        cap = cv2.VideoCapture(dev["dev"], cv2.CAP_V4L2)
        opened = cap.isOpened()
        cap.release()
        if opened:
            return dev["dev"]

    raise RuntimeError(f"no usable V4L2 color device found for serial={serial}; matches={matches}")


class V4L2CameraPublisher:
    def __init__(self, name, serial, width, height, fps, publish_raw, publish_compressed, jpeg_quality):
        self.name = name
        self.serial = serial
        self.width = width
        self.height = height
        self.fps = fps
        self.publish_raw = publish_raw
        self.publish_compressed = publish_compressed
        self.jpeg_quality = jpeg_quality
        self.device = None
        self.cap = None
        self.raw_pub = None
        self.compressed_pub = None
        self.frames_published = 0

    @property
    def color_topic(self) -> str:
        return f"/{self.name}/camera/color/image_raw"

    @property
    def compressed_topic(self) -> str:
        return f"{self.color_topic}/compressed"

    def init_publishers(self):
        if self.publish_raw:
            self.raw_pub = rospy.Publisher(self.color_topic, Image, queue_size=2)
        if self.publish_compressed:
            self.compressed_pub = rospy.Publisher(self.compressed_topic, CompressedImage, queue_size=2)

    def start_pipeline(self):
        if self.cap is not None and self.cap.isOpened():
            return True

        self.device = find_v4l2_color_device(self.serial)
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        if not cap.isOpened():
            cap.release()
            rospy.logwarn("[%s] failed to open %s", self.name, self.device)
            return False

        self.cap = cap
        rospy.loginfo(
            "[%s] V4L2 camera started: serial=%s, dev=%s, topic=%s",
            self.name,
            self.serial,
            self.device,
            self.compressed_topic if self.publish_compressed else self.color_topic,
        )
        return True

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def poll_once(self):
        if self.cap is None and not self.start_pipeline():
            time.sleep(0.2)
            return
        ok, frame = self.cap.read()
        if not ok or frame is None:
            rospy.logwarn_throttle(2.0, "[%s] V4L2 read failed on %s", self.name, self.device)
            self.stop()
            return
        self._publish_frame(frame, rospy.Time.now())
        self.frames_published += 1

    def _publish_frame(self, bgr: np.ndarray, stamp: rospy.Time):
        header = Header()
        header.stamp = stamp
        header.frame_id = f"{self.name}_color_optical_frame"

        if self.raw_pub is not None:
            raw = Image()
            raw.header = header
            raw.height = int(bgr.shape[0])
            raw.width = int(bgr.shape[1])
            raw.encoding = "bgr8"
            raw.is_bigendian = False
            raw.step = int(bgr.shape[1] * bgr.shape[2])
            raw.data = bgr.tobytes()
            self.raw_pub.publish(raw)

        if self.compressed_pub is not None:
            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                rospy.logwarn_throttle(2.0, "[%s] jpeg encode failed", self.name)
                return
            msg = CompressedImage()
            msg.header = header
            msg.format = "jpeg"
            msg.data = encoded.tobytes()
            self.compressed_pub.publish(msg)


def parse_args():
    parser = argparse.ArgumentParser(description="Publish Galaxea RealSense RGB streams with pyrealsense2.")
    parser.add_argument("--left-serial", default=CAMERAS["left_wrist_camera"])
    parser.add_argument("--right-serial", default=CAMERAS["right_wrist_camera"])
    parser.add_argument("--high-serial", default=CAMERAS["high_camera"])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--backend", choices=["v4l2", "pyrealsense2"], default="v4l2")
    parser.add_argument("--raw", action="store_true", help="Also publish raw sensor_msgs/Image topics.")
    parser.add_argument("--no-compressed", action="store_true", help="Disable compressed image topics.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["left", "right", "high", "left_wrist_camera", "right_wrist_camera", "high_camera"],
        default=None,
        help="Only start selected cameras. Useful for debugging.",
    )
    parser.add_argument("--list-only", action="store_true", help="List RealSense devices and exit.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.backend == "pyrealsense2":
        devices = list_devices()
        print("RealSense devices:")
    else:
        devices = list_v4l2_devices()
        print("RealSense V4L2 devices:")
    for dev in devices:
        print(f"  {dev}", flush=True)

    if args.list_only:
        return 0

    rospy.init_node("galaxea_realsense_publisher", anonymous=False)
    selected = None
    if args.only:
        aliases = {"left": "left_wrist_camera", "right": "right_wrist_camera", "high": "high_camera"}
        selected = {aliases.get(name, name) for name in args.only}

    camera_cls = CameraPublisher if args.backend == "pyrealsense2" else V4L2CameraPublisher
    if args.backend == "pyrealsense2":
        cameras = [
            camera_cls("left_wrist_camera", args.left_serial, args.width, args.height, args.fps, args.raw, not args.no_compressed, args.jpeg_quality, args.retry_delay),
            camera_cls("right_wrist_camera", args.right_serial, args.width, args.height, args.fps, args.raw, not args.no_compressed, args.jpeg_quality, args.retry_delay),
            camera_cls("high_camera", args.high_serial, args.width, args.height, args.fps, args.raw, not args.no_compressed, args.jpeg_quality, args.retry_delay),
        ]
    else:
        cameras = [
            camera_cls("left_wrist_camera", args.left_serial, args.width, args.height, args.fps, args.raw, not args.no_compressed, args.jpeg_quality),
            camera_cls("right_wrist_camera", args.right_serial, args.width, args.height, args.fps, args.raw, not args.no_compressed, args.jpeg_quality),
            camera_cls("high_camera", args.high_serial, args.width, args.height, args.fps, args.raw, not args.no_compressed, args.jpeg_quality),
        ]
    if selected is not None:
        cameras = [cam for cam in cameras if cam.name in selected]

    def stop(_signum=None, _frame=None):
        for camera in cameras:
            camera.stop()
        try:
            rospy.signal_shutdown("signal received")
        except Exception:
            pass

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    for camera in cameras:
        camera.init_publishers()
        camera.start_pipeline()
        time.sleep(0.5)

    rate = rospy.Rate(max(30, args.fps * max(1, len(cameras))))
    last_status = time.time()
    while not rospy.is_shutdown():
        for camera in cameras:
            camera.poll_once()
        if time.time() - last_status >= 5.0:
            status = ", ".join(f"{c.name}:{c.frames_published}" for c in cameras)
            rospy.loginfo("published frames: %s", status)
            last_status = time.time()
        rate.sleep()

    stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
