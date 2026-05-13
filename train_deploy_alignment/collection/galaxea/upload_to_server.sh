#!/usr/bin/env bash
# ============================================================================
# upload_to_server.sh
# rsync new R1 demo data from Jetson (client) to 5090 (server) over LAN.
#
# Usage:
#   ./upload_to_server.sh [dataset_name]
#
# Prerequisites:
#   1. SSH key-based auth configured: ssh-copy-id nvidia@<server_ip>
#   2. Update SERVER_IP, SERVER_USER, LOCAL_DIR, REMOTE_DIR below.
# ============================================================================

set -euo pipefail

# ---------- CONFIGURATION (adjust these for your setup) --------------------
SERVER_IP="${SERVER_IP:-192.168.1.100}"
SERVER_USER="${SERVER_USER:-nvidia}"
LOCAL_DIR="${LOCAL_DIR:-/home/nvidia/r1_data}"
REMOTE_DIR="${REMOTE_DIR:-/home/nvidia/r1_data}"
# --------------------------------------------------------------------------

DATASET_NAME="${1:-r1_demo}"

LOCAL_PATH="${LOCAL_DIR}/${DATASET_NAME}"
REMOTE_PATH="${SERVER_USER}@${SERVER_IP}:${REMOTE_DIR}/${DATASET_NAME}"

echo "============================================"
echo "Uploading R1 demo data to 5090 server"
echo "============================================"
echo "  Source:      ${LOCAL_PATH}"
echo "  Destination: ${REMOTE_PATH}"
echo "============================================"

if [ ! -d "${LOCAL_PATH}" ]; then
    echo "ERROR: Local dataset directory not found: ${LOCAL_PATH}"
    exit 1
fi

# Dry-run first to show what will be transferred
echo ""
echo ">>> Dry-run preview (files to transfer):"
rsync -avzn --progress "${LOCAL_PATH}/" "${REMOTE_PATH}/"

echo ""
read -rp "Proceed with upload? [y/N] " CONFIRM
if [ "${CONFIRM,,}" != "y" ]; then
    echo "Upload cancelled."
    exit 0
fi

echo ""
echo ">>> Transferring data..."
rsync -avzP "${LOCAL_PATH}/" "${REMOTE_PATH}/"

echo ""
echo "Upload complete."
echo ""
echo "On the 5090 server, run the converter to build LeRobot datasets:"
echo "  cd /home/nvidia/kai0/train_deploy_alignment/collection/server"
echo "  python receive_and_convert.py --config config_server.yaml"
