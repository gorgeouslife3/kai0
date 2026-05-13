#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ROS_SETUP="${ROS_SETUP:-/home/nvidia/test/install/setup.bash}"
CAN_IFACE="${CAN_IFACE:-can0}"
CAN_BITRATE="${CAN_BITRATE:-1000000}"
CAN_DBITRATE="${CAN_DBITRATE:-5000000}"
BRINGUP_LAUNCH="${BRINGUP_LAUNCH:-${ROOT_DIR}/hardware_bringup/launch/r1_hardware_bringup.launch}"

log() {
  printf '[r1-hardware] %s\n' "$*"
}

if [[ ! -f "${ROS_SETUP}" ]]; then
  log "ROS setup file not found: ${ROS_SETUP}"
  exit 1
fi

if ! ip link show "${CAN_IFACE}" >/dev/null 2>&1; then
  log "CAN interface not found: ${CAN_IFACE}"
  exit 1
fi

log "Preparing ${CAN_IFACE}; sudo may ask for a password"
sudo -v

log "Bringing ${CAN_IFACE} down"
sudo ip link set "${CAN_IFACE}" down || true

log "Configuring ${CAN_IFACE}: bitrate=${CAN_BITRATE}, dbitrate=${CAN_DBITRATE}, fd=on"
sudo ip link set dev "${CAN_IFACE}" type can bitrate "${CAN_BITRATE}" dbitrate "${CAN_DBITRATE}" fd on

log "Bringing ${CAN_IFACE} up"
sudo ip link set "${CAN_IFACE}" up
ip -details link show "${CAN_IFACE}" | sed 's/^/[can] /'

log "Sourcing ROS environment: ${ROS_SETUP}"
# shellcheck disable=SC1090
source "${ROS_SETUP}"

log "Launching hardware bringup: ${BRINGUP_LAUNCH}"
exec roslaunch "${BRINGUP_LAUNCH}"
