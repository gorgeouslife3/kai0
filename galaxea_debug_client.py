#!/usr/bin/env python3
"""Minimal Galaxea/OpenPI websocket debug client.

This script sends fake 14-D robot state and three random images to the OpenPI
policy server. It does not publish any robot command. If actions are returned,
it optionally calls a Galaxea SDK status-print function to help distinguish
"server did not answer" from "robot execution path did not move".
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent
OPENPI_CLIENT_SRC = REPO_ROOT / "packages" / "openpi-client" / "src"
if OPENPI_CLIENT_SRC.exists():
    sys.path.insert(0, str(OPENPI_CLIENT_SRC))

from openpi_client import websocket_client_policy  # noqa: E402


DEFAULT_SDK_MODULE_CANDIDATES = (
    "galaxea_sdk",
    "galaxea",
    "HDAS",
    "hdas",
    "r1_sdk",
)


def _make_fake_payload(args: argparse.Namespace, rng: np.random.Generator) -> dict[str, Any]:
    height, width = args.image_size
    image_shape = (3, height, width)

    state = rng.uniform(args.state_low, args.state_high, size=(14,)).astype(np.float32)
    images = {
        "top_head": rng.integers(0, 256, size=image_shape, dtype=np.uint8),
        "hand_right": rng.integers(0, 256, size=image_shape, dtype=np.uint8),
        "hand_left": rng.integers(0, 256, size=image_shape, dtype=np.uint8),
    }
    return {
        "state": state,
        "images": images,
        "prompt": args.prompt,
    }


def _summarize_array(name: str, value: Any, max_items: int = 14) -> None:
    arr = np.asarray(value)
    flat = arr.reshape(-1) if arr.size else arr
    preview = np.array2string(flat[:max_items], precision=5, suppress_small=False)
    print(f"{name}: shape={arr.shape}, dtype={arr.dtype}, preview={preview}")
    if arr.size:
        print(
            f"{name}: min={float(np.min(arr)):.6f}, "
            f"max={float(np.max(arr)):.6f}, mean={float(np.mean(arr)):.6f}"
        )


def _load_print_arm_status(args: argparse.Namespace):
    module_names = []
    if args.sdk_module:
        module_names.append(args.sdk_module)
    module_names.extend(name for name in DEFAULT_SDK_MODULE_CANDIDATES if name not in module_names)

    errors = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            errors.append(f"{module_name}: import failed: {exc}")
            continue

        fn = getattr(module, args.sdk_function, None)
        if callable(fn):
            print(f"[SDK] 找到 {module_name}.{args.sdk_function}()")
            return fn
        errors.append(f"{module_name}: no callable {args.sdk_function}")

    if args.require_sdk_status:
        details = "\n  ".join(errors)
        raise RuntimeError(f"找不到 SDK 打印函数 {args.sdk_function}。尝试结果:\n  {details}")

    print(f"[SDK] 未找到 {args.sdk_function}()，跳过 SDK 状态打印。")
    if args.verbose_sdk_errors:
        print("[SDK] 尝试详情:")
        for error in errors:
            print(f"  - {error}")
    return None


def _call_print_arm_status(fn) -> None:
    if fn is None:
        return

    print("[SDK] 收到 actions，调用 print_arm_status() ...")
    try:
        result = fn()
    except TypeError:
        # Some SDKs expose the function as a method-like helper that accepts no
        # useful inputs here. Keep this debug client non-invasive and report it.
        print("[SDK] print_arm_status() 调用失败：函数签名不是无参形式。")
        raise

    if result is not None:
        print(f"[SDK] print_arm_status() 返回: {result}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Send fake Galaxea observations to an OpenPI policy server.")
    parser.add_argument("--host", type=str, default="localhost", help="OpenPI policy server IP/host.")
    parser.add_argument("--port", type=int, default=8000, help="OpenPI policy server port.")
    parser.add_argument("--api-key", type=str, default=None, help="Optional OpenPI policy server API key.")
    parser.add_argument("--prompt", type=str, default="Flatten and fold the cloth.", help="Policy language prompt.")
    parser.add_argument("--num-requests", type=int, default=1, help="Number of fake observations to send.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between requests.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--image-size", nargs=2, type=int, default=[224, 224], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--state-low", type=float, default=-0.5, help="Lower bound for fake 14-D state.")
    parser.add_argument("--state-high", type=float, default=0.5, help="Upper bound for fake 14-D state.")
    parser.add_argument("--sdk-module", type=str, default="", help="Module that provides print_arm_status.")
    parser.add_argument("--sdk-function", type=str, default="print_arm_status", help="SDK status-print function name.")
    parser.add_argument("--require-sdk-status", action="store_true", help="Fail if SDK status function is not found.")
    parser.add_argument("--verbose-sdk-errors", action="store_true", help="Print SDK import lookup errors.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_requests < 1:
        raise ValueError("--num-requests must be >= 1")
    if len(args.image_size) != 2 or min(args.image_size) <= 0:
        raise ValueError("--image-size must be two positive integers")

    print(f"[ENV] PYTHONPATH={os.environ.get('PYTHONPATH', '')}")
    print(f"[CLIENT] 连接 OpenPI server: {args.host}:{args.port}")
    policy = websocket_client_policy.WebsocketClientPolicy(args.host, args.port, api_key=args.api_key)
    print(f"[CLIENT] server metadata: {policy.get_server_metadata()}")

    print_arm_status = _load_print_arm_status(args)
    rng = np.random.default_rng(args.seed)

    for request_idx in range(args.num_requests):
        print(f"\n[REQUEST {request_idx + 1}/{args.num_requests}] 构造随机观测")
        payload = _make_fake_payload(args, rng)
        _summarize_array("state", payload["state"])
        for image_name, image in payload["images"].items():
            _summarize_array(f"images.{image_name}", image, max_items=8)
        print(f"prompt: {payload['prompt']!r}")

        start = time.time()
        result = policy.infer(payload)
        elapsed = time.time() - start
        print(f"[RESPONSE] infer 用时: {elapsed:.4f}s")
        print(f"[RESPONSE] keys: {list(result.keys())}")

        actions = result.get("actions")
        if actions is None:
            print("[RESPONSE] 没有收到 actions：更像是 server/policy 输出侧问题。")
        else:
            _summarize_array("actions", actions, max_items=28)
            _call_print_arm_status(print_arm_status)

        if request_idx + 1 < args.num_requests and args.sleep > 0:
            time.sleep(args.sleep)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
