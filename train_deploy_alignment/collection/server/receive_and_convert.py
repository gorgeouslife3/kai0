#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""
Server-side data receiver and HDF5 → LeRobot converter.

Runs on the 5090 training server. Watches incoming data directories,
validates new episodes, and converts them to LeRobot format for training.

Two modes:
  --once     Process all pending episodes once and exit.
  --watch    Continuously poll for new data (default).

Usage:
  python receive_and_convert.py --config config_server.yaml           # watch mode
  python receive_and_convert.py --config config_server.yaml --once    # one-shot

Requirements on the 5090 server:
  - The full train_deploy_alignment repo (or at least data_augment/)
  - mini_lerobot installed: pip install -e data_augment/mini_lerobot
  - PYTHONPATH includes data_augment/mini_lerobot for the 'interface' module
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set

import h5py
import yaml


# ---------------------------------------------------------------------------
# Episode validation
# ---------------------------------------------------------------------------

def validate_episode(hdf5_path: str, camera_names: List[str]) -> Optional[str]:
    """Validate HDF5 episode integrity. Returns error string or None if valid."""
    try:
        with h5py.File(hdf5_path, "r") as f:
            # Check required datasets
            required = ["/observations/qpos", "/observations/qvel", "/observations/effort", "/action"]
            for key in required:
                if key not in f:
                    return f"Missing dataset: {key}"
                if f[key].shape[0] == 0:
                    return f"Empty dataset: {key}"

            n_frames = f["/action"].shape[0]
            for key in required:
                if f[key].shape[0] != n_frames:
                    return f"Frame count mismatch: /action={n_frames}, {key}={f[key].shape[0]}"

            if n_frames < 2:
                return "Episode has fewer than 2 frames"

        # Check for corresponding video files
        hdf5_dir = os.path.dirname(hdf5_path)
        ep_stem = os.path.splitext(os.path.basename(hdf5_path))[0]  # e.g. episode_0
        ep_idx = ep_stem.split("_")[-1]
        video_dir = os.path.join(hdf5_dir, "video")

        for cam in camera_names:
            cam_video_dir = os.path.join(video_dir, cam)
            video_file = os.path.join(cam_video_dir, f"episode_{ep_idx}.mp4")
            if not os.path.exists(video_file):
                return f"Missing video for {cam}: {video_file}"

        return None
    except Exception as exc:
        return f"Validation exception: {exc}"


def get_file_hash(filepath: str) -> str:
    """MD5 hash of file for change detection."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# ---------------------------------------------------------------------------
# LeRobot converter (calls existing convert_h5_lerobot.py)
# ---------------------------------------------------------------------------

def convert_to_lerobot(
    data_dir: str,
    save_dir: str,
    repo_id: str,
    task_prompt: str = "",
    save_repoid: Optional[str] = None,
    max_workers: int = 8,
    features_json: Optional[str] = None,
    overwrite: bool = False,
) -> bool:
    """Call data_augment/convert_h5_lerobot.py to build LeRobot dataset."""

    # Resolve converter script path (relative to this file or absolute)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", "..", ".."))
    converter = os.path.join(repo_root, "data_augment", "convert_h5_lerobot.py")

    if not os.path.exists(converter):
        print(f"ERROR: Converter script not found: {converter}")
        return False

    cmd = [
        sys.executable, converter,
        data_dir,
        save_dir,
        repo_id,
        "--max-workers", str(max_workers),
    ]

    if task_prompt:
        cmd += ["--prompt", task_prompt]
    if save_repoid:
        cmd += ["--save-repoid", save_repoid]
    if features_json and os.path.exists(features_json):
        cmd += ["--features-json", features_json]
    if overwrite:
        cmd.append("--overwrite")

    # mini_lerobot must be on PYTHONPATH
    mini_lerobot_path = os.path.join(repo_root, "data_augment", "mini_lerobot")
    env = os.environ.copy()
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = f"{mini_lerobot_path}:{env['PYTHONPATH']}"
    else:
        env["PYTHONPATH"] = mini_lerobot_path

    print(f"  Running converter: {' '.join(cmd)}")
    try:
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        if result.returncode != 0:
            print(f"  Converter stderr:\n{result.stderr}")
            return False
        print(f"  Converter stdout:\n{result.stdout[-500:]}")
        return True
    except subprocess.TimeoutExpired:
        print("  Converter timed out (1 hour)")
        return False
    except Exception as exc:
        print(f"  Converter exception: {exc}")
        return False


# ---------------------------------------------------------------------------
# State tracking
# ---------------------------------------------------------------------------

def load_state(state_file: str) -> Dict:
    """Load processing state from JSON."""
    if os.path.exists(state_file):
        with open(state_file, "r") as f:
            return json.load(f)
    return {"processed_episodes": {}, "last_run": None}


def save_state(state_file: str, state: Dict):
    state["last_run"] = datetime.now().isoformat()
    os.makedirs(os.path.dirname(state_file), exist_ok=True)
    with open(state_file, "w") as f:
        json.dump(state, f, indent=2)


# ---------------------------------------------------------------------------
# Main processing logic
# ---------------------------------------------------------------------------

def process_all(
    config: dict,
    camera_names: List[str],
    processed_state: Dict,
) -> int:
    """Process all pending HDF5 episodes. Returns number converted."""
    data_root = config.get("data", {}).get("data_dir", "/home/nvidia/r1_data")
    repo_ids = config.get("data", {}).get("repo_ids", [])
    save_root = config.get("data", {}).get("save_dir", "/home/nvidia/lerobot_data")
    task_prompt = config.get("task", {}).get("prompt", "")
    max_workers = config.get("conversion", {}).get("max_workers", 8)
    overwrite = config.get("conversion", {}).get("overwrite", False)
    features_json = config.get("conversion", {}).get("features_json", None)
    skip_invalid = config.get("validation", {}).get("skip_invalid", True)

    if not repo_ids:
        print("No repo_ids configured. Scanning data_dir for subdirectories...")
        try:
            repo_ids = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
            print(f"  Found: {repo_ids}")
        except Exception:
            print(f"  Data directory not found: {data_root}")
            return 0

    converted_count = 0

    for repo_id in repo_ids:
        repo_dir = os.path.join(data_root, repo_id)
        if not os.path.isdir(repo_dir):
            print(f"  Skipping non-existent: {repo_dir}")
            continue

        print(f"\n{'='*60}")
        print(f"Processing repo_id: {repo_id}")
        print(f"  Directory: {repo_dir}")
        print(f"{'='*60}")

        # Find all HDF5 files
        hdf5_files = sorted([
            os.path.join(repo_dir, f)
            for f in os.listdir(repo_dir)
            if f.startswith("episode_") and f.endswith(".hdf5")
        ])

        if not hdf5_files:
            print("  No HDF5 episodes found.")
            continue

        print(f"  Found {len(hdf5_files)} episode(s)")

        valid_hdf5s = []
        for hdf5_path in hdf5_files:
            ep_name = os.path.basename(hdf5_path)
            file_hash = get_file_hash(hdf5_path)

            # Skip already processed
            prev = processed_state["processed_episodes"].get(ep_name, {})
            if prev.get("hash") == file_hash and not overwrite:
                print(f"  SKIP (unchanged): {ep_name}")
                continue

            # Validate
            error = validate_episode(hdf5_path, camera_names)
            if error:
                print(f"  INVALID: {ep_name} — {error}")
                if skip_invalid:
                    continue
            else:
                print(f"  VALID: {ep_name} ({h5py.File(hdf5_path, 'r')['/action'].shape[0]} frames)")

            valid_hdf5s.append((hdf5_path, file_hash))

        if not valid_hdf5s:
            print("  No new/valid episodes to convert.")
            continue

        # Convert to LeRobot
        save_repoid = config.get("data", {}).get("save_repoid", f"{repo_id}_lerobot")
        success = convert_to_lerobot(
            data_dir=data_root,
            save_dir=save_root,
            repo_id=repo_id,
            task_prompt=task_prompt,
            save_repoid=save_repoid,
            max_workers=max_workers,
            features_json=features_json,
            overwrite=overwrite,
        )

        if success:
            for hdf5_path, file_hash in valid_hdf5s:
                ep_name = os.path.basename(hdf5_path)
                processed_state["processed_episodes"][ep_name] = {
                    "hash": file_hash,
                    "converted_at": datetime.now().isoformat(),
                    "repo_id": repo_id,
                }
            converted_count += len(valid_hdf5s)
            print(f"  Converted {len(valid_hdf5s)} episode(s) → {save_root}/{repo_id}/{save_repoid}")
        else:
            print("  Conversion FAILED. See errors above.")

    return converted_count


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def get_args():
    parser = argparse.ArgumentParser(description="R1 data receiver & LeRobot converter (5090 server)")
    parser.add_argument("--config", type=str, default="config_server.yaml", help="YAML config file path")
    parser.add_argument("--once", action="store_true", help="Run once and exit (no polling)")
    parser.add_argument("--watch-interval", type=int, default=None, help="Polling interval in seconds (overrides config)")
    return parser.parse_args()


def main():
    args = get_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(script_dir, args.config) if not os.path.isabs(args.config) else args.config
    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    camera_names = config.get("data", {}).get("camera_names", ["cam_high", "cam_left_wrist", "cam_right_wrist"])
    state_file = config.get("state", {}).get("state_file", os.path.join(script_dir, ".converter_state.json"))
    watch_interval = args.watch_interval or config.get("watch", {}).get("interval_seconds", 30)

    print("=" * 60)
    print("R1 Data Receiver & LeRobot Converter")
    print("=" * 60)
    print(f"  Mode:         {'once' if args.once else f'watch (every {watch_interval}s)'}")
    print(f"  Data root:    {config.get('data', {}).get('data_dir', '/home/nvidia/r1_data')}")
    print(f"  Save root:    {config.get('data', {}).get('save_dir', '/home/nvidia/lerobot_data')}")
    print(f"  State file:   {state_file}")
    print("=" * 60)

    state = load_state(state_file)

    try:
        if args.once:
            n = process_all(config, camera_names, state)
            save_state(state_file, state)
            print(f"\nDone. {n} episode(s) converted.")
        else:
            print(f"\nWatching for new data (every {watch_interval}s)...")
            while True:
                n = process_all(config, camera_names, state)
                if n > 0:
                    save_state(state_file, state)
                    print(f"\n{datetime.now().strftime('%H:%M:%S')}: {n} episode(s) converted. Watching...")
                else:
                    print(f"\n{datetime.now().strftime('%H:%M:%S')}: No new episodes. Waiting {watch_interval}s...")
                time.sleep(watch_interval)
    except KeyboardInterrupt:
        save_state(state_file, state)
        print("\nShutdown.")


if __name__ == "__main__":
    main()
