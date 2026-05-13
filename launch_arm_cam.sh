#!/bin/bash

ROS_SETUP=/opt/ros/noetic/setup.bash
ARM_WS=/home/nvidia/test/install
KAI0_WS=/home/nvidia/kai0

start_session() {
    local session_name="$1"
    local command="$2"

    if tmux has-session -t "${session_name}" 2>/dev/null; then
        echo "发现旧${session_name}, 正在关闭..."
        tmux kill-session -t "${session_name}"
    fi

    tmux new-session -d -s "${session_name}" \
        "bash -lc 'source ${ROS_SETUP} && ${command}; status=\$?; echo; echo \"[${session_name}] 已退出，状态码: \$status\"; echo \"窗口已保留，方便查看上面的报错。按 Ctrl-b d 可退出 tmux。\"; exec bash'"
}

start_session roscore \
    "roscore"

sleep 3

start_session mmp_jointTrackerdemo \
    "cd ${ARM_WS} && source setup.bash && roslaunch mobiman mmp_jointTrackerdemo.launch"

sleep 1

start_session left_arm \
    "cd ${ARM_WS} && source setup.bash && roslaunch mobiman SampleA_left_arm_relaxed_ik_mit.launch"

sleep 1

start_session right_arm \
    "cd ${ARM_WS} && source setup.bash && roslaunch mobiman SampleA_right_arm_relaxed_ik_mit.launch"

sleep 1

for old_camera_session in left_camera right_camera high_camera; do
    if tmux has-session -t "${old_camera_session}" 2>/dev/null; then
        echo "发现旧${old_camera_session}, 正在关闭..."
        tmux kill-session -t "${old_camera_session}"
    fi
done

start_session galaxea_cameras \
    "cd ${KAI0_WS} && source /home/nvidia/test/install/setup.bash && python3 galaxea_realsense_publisher.py"

echo "已启动 tmux sessions: roscore, mmp_jointTrackerdemo, left_arm, right_arm, galaxea_cameras"
echo "查看状态: tmux ls"
echo "查看相机窗口: tmux attach -t galaxea_cameras"

# LEFT_SERIAL = "333422301212"   # D455
# RIGHT_SERIAL = "346522071650"  # D435i
# HIGH_camera = "347622072588"   # D435i
