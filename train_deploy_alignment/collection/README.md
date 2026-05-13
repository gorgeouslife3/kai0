# Galaxea R1 Data Collection → 5090 Training Pipeline

端到端数据采集流水线：在 Galaxea R1 机器人上通过 HDAS 拖拽示教录制演示数据，经局域网同步到 5090 训练服务器，自动转换为 LeRobot 格式供模型微调使用。

## 架构总览

```
┌──────────────────────────────────────────────────────────────────┐
│                     Jetson (Client)                              │
│                                                                  │
│  ┌─────────────┐   ┌──────────────┐   ┌────────────────────┐   │
│  │ R1 HDAS     │   │ ROS1 Topics  │   │ collect_r1_demo.py │   │
│  │ drag-teach   │──▶│  - cameras   │──▶│  - 时间同步采集     │   │
│  │ (人手拖拽)    │   │  - joints    │   │  - HDF5 + MP4 存储 │   │
│  │              │   │  - grippers  │   │  - 键盘控制         │   │
│  └─────────────┘   └──────────────┘   └────────┬───────────┘   │
│                                                 │               │
│                                    upload_to_server.sh          │
│                                         │ rsync over SSH         │
├─────────────────────────────────────────┼───────────────────────┤
│                                         ▼                       │
│                      ┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐    │
│                      │     5090 Training Server           │     │
│                      │                                    │     │
│                      │  ┌──────────────────────────────┐ │     │
│                      │  │ receive_and_convert.py       │ │     │
│                      │  │  - 监控新数据                  │ │     │
│                      │  │  - 校验HDF5完整性              │ │     │
│                      │  │  - HDF5 → LeRobot 转换        │ │     │
│                      │  └──────────────┬───────────────┘ │     │
│                      │                 │                  │     │
│                      │                 ▼                  │     │
│                      │  ┌──────────────────────────────┐ │     │
│                      │  │ LeRobot Dataset              │ │     │
│                      │  │ (可直接用于模型微调)            │ │     │
│                      │  └──────────────────────────────┘ │     │
│                      └ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘    │
└──────────────────────────────────────────────────────────────────┘
```

## 数据格式

### 采集的原始数据 (HDF5)

每个 episode 存储为一个 HDF5 文件 + 3 路 MP4 视频：

```
r1_data/
└── <task_name>/
    ├── episode_0.hdf5          # HDF5 episode 文件
    ├── episode_1.hdf5
    └── video/
        ├── cam_high/
        │   ├── episode_0.mp4   # 头部相机视频
        │   └── episode_1.mp4
        ├── cam_left_wrist/
        │   ├── episode_0.mp4   # 左手腕相机视频
        │   └── episode_1.mp4
        └── cam_right_wrist/
            ├── episode_0.mp4   # 右手腕相机视频
            └── episode_1.mp4
```

### HDF5 内部结构

| Dataset | Shape | 说明 |
|---------|-------|------|
| `/observations/qpos` | `(N, 14)` | 关节位置 [左臂6关节+左爪, 右臂6关节+右爪] |
| `/observations/qvel` | `(N, 14)` | 关节速度 |
| `/observations/effort` | `(N, 14)` | 关节力矩/电流 |
| `/action` | `(N, 14)` | 动作标签 = 拖拽示教时的关节位置 |
| `/base_action` | `(N, 2)` | 移动底盘速度 [linear_x, angular_z] |

> 14 维布局与 OpenPI/pi0.5 策略一致：`[left_j1..j6, left_gripper, right_j1..j6, right_gripper]`

### 转换后的 LeRobot 格式

HDF5 经 `receive_and_convert.py` 调用 `data_augment/convert_h5_lerobot.py` 转换为 LeRobot 标准格式：

```
lerobot_data/
└── <repo_id>/
    └── <save_repoid>/
        ├── data/
        │   └── chunk-000/
        │       ├── episode_000000.parquet
        │       └── ...
        ├── meta/
        │   ├── episodes.jsonl
        │   ├── info.json
        │   └── stats.json
        └── videos/
            ├── cam_high/
            ├── cam_left_wrist/
            └── cam_right_wrist/
```

---

## 前置条件

### Jetson (Client) 端

- ROS 1 Noetic，HDAS 驱动正常启动
- R1 机器人 CAN 总线已连接
- 三个 Realsense/摄像头在发布 image topics
- Python 环境: `rospy`, `cv_bridge`, `numpy`, `opencv-python`, `h5py`, `dm_env`, `pyyaml`, `av`, `pynput`
- **SSH 免密登录 5090 服务器**（如需自动上传）

```bash
# 在 Jetson 上执行一次，配置免密登录
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ""
ssh-copy-id nvidia@<5090_IP>
```

### 5090 (Server) 端

- Python 环境: `pyyaml`, `h5py`（用于校验）
- **需要完整的 `train_deploy_alignment` 仓库**（至少 `data_augment/`）
- **mini_lerobot 已安装**（用于 LeRobot 转换）

```bash
# 在 5090 上执行（首次）
cd /path/to/train_deploy_alignment
pip install -e data_augment/mini_lerobot
export PYTHONPATH="$(pwd)/data_augment/mini_lerobot:$PYTHONPATH"
```

---

## 操作流程

### Step 1 — 启动 R1 机器人 (Jetson)

```bash
# 1. 启动 CAN 总线
sudo ip link set dev can0 type can bitrate 1000000 dbitrate 5000000 fd on
sudo ip link set up can0

# 2. 启动 HDAS
source /path/to/install/setup.bash
roslaunch HDAS r1.launch

# 3. 启动摄像头驱动（根据你的实际 launch 文件调整）
roslaunch realsense2_camera rs_r1_cameras.launch
```

确认所有 topic 正常发布：

```bash
rostopic list | grep -E "camera|hdas|feedback"
# 预期看到:
#   /hdas/camera_head/left_raw/image_raw_color/compressed
#   /hdas/camera_wrist_left/color/image_raw/compressed
#   /hdas/camera_wrist_right/color/image_raw/compressed
#   /hdas/feedback_arm_left
#   /hdas/feedback_arm_right
#   /hdas/feedback_gripper_left
#   /hdas/feedback_gripper_right
```

### Step 2 — 进入 HDAS 拖拽示教模式 (Jetson)

按照 R1 操作手册，将 HDAS 切换到 **drag-teach (拖拽示教) 模式**。此时你可以用手拖拽机器人双臂，HDAS 会持续发布关节反馈。

> **安全提醒**：拖拽示教前请确认机器人处于零力/柔顺模式，避免电机强行抵抗人力。

### Step 3 — 配置并启动采集客户端 (Jetson)

**3a. 编辑配置文件**

```bash
cd train_deploy_alignment/collection/galaxea
cp config_client.yaml config_client.local.yaml   # 本地配置（不要提交到 git）
```

修改 `config_client.local.yaml` 中的关键参数：

```yaml
task:
  name: "fold_shirt"          # 任务名称，决定存储目录名
  prompt: "fold the shirt"    # 任务描述（可选）

collection:
  save_dir: "/home/nvidia/r1_data"   # 数据存储路径
  frame_rate: 30

ros:
  topics:
    img_front: "/hdas/camera_head/left_raw/image_raw_color/compressed"
    img_left:  "/hdas/camera_wrist_left/color/image_raw/compressed"
    img_right: "/hdas/camera_wrist_right/color/image_raw/compressed"
    arm_left_feedback:  "/hdas/feedback_arm_left"
    arm_right_feedback: "/hdas/feedback_arm_right"

server:
  host: "192.168.1.100"       # 5090 服务器 IP
  auto_upload: true           # 保存后自动上传
```

**3b. 启动采集**

```bash
cd train_deploy_alignment/collection/galaxea
python collect_r1_demo.py --config config_client.local.yaml
```

启动后你会看到：

```
============================================================
Galaxea R1 Data Collection Client
============================================================
  Task:           fold_shirt
  Save directory: /home/nvidia/r1_data/fold_shirt
  Next episode:   0
  Cameras:        ['cam_high', 'cam_left_wrist', 'cam_right_wrist']
  Server host:    192.168.1.100
============================================================

Controls:
  Space — start / stop recording
  s     — save episode
  q     — quit

Press Space to START recording a new episode...
```

### Step 4 — 录制演示 (Jetson)

1. **拖拽机器人**完成完整的任务动作
2. 准备好后按 **Space** 开始录制
3. 继续拖拽机器人完成演示 → 屏幕会显示已录制的帧数
4. 完成后按 **Space** 停止录制
5. 按 **s** 保存（会生成 HDF5 + MP4 视频）

```
RECORDING — drag the robot arms to demonstrate the task.
Press Space to stop recording.
============================================================

  Frames recorded: 50
  Frames recorded: 100
  ...

>>> Recording stopped. 287 frames captured.

HDF5 saved (287 frames, 0.8s): /home/nvidia/r1_data/fold_shirt/episode_0.hdf5
Exporting videos...
  Video saved: .../video/cam_high/episode_0.mp4
  Video saved: .../video/cam_left_wrist/episode_0.mp4
  Video saved: .../video/cam_right_wrist/episode_0.mp4
Video export done (4.2s total)
```

**键盘控制一览：**

| 按键 | 功能 |
|------|------|
| `Space` | 开始 / 停止录制 |
| `s` | 保存当前 episode 到磁盘（仅在停止录制后有效） |
| `q` | 退出程序 |

### Step 5 — 上传数据到 5090 (Jetson)

**方式 A：自动上传**

在 `config_client.local.yaml` 中设置：
```yaml
server:
  auto_upload: true
```

每次保存 episode 后自动调用 `upload_to_server.sh` 同步。

**方式 B：手动上传**

```bash
cd train_deploy_alignment/collection/galaxea
./upload_to_server.sh fold_shirt
```

上传脚本会先展示 dry-run（预览哪些文件将被传输），确认后执行 rsync。

### Step 6 — 转换数据为 LeRobot 格式 (5090)

**6a. 编辑服务器配置**

```bash
cd train_deploy_alignment/collection/server
cp config_server.yaml config_server.local.yaml
```

修改 `config_server.local.yaml`：

```yaml
data:
  data_dir: "/home/nvidia/r1_data"          # rsync 落地目录
  save_dir: "/home/nvidia/lerobot_data"     # LeRobot 输出目录
  save_repoid: "fold_shirt_lerobot"

task:
  prompt: "fold the shirt"

conversion:
  max_workers: 8                             # 5090 可以开高并发
```

**6b. 一次性转换**

```bash
cd /path/to/train_deploy_alignment/collection/server

# 需要 mini_lerobot 在 PYTHONPATH 中
export PYTHONPATH="/path/to/train_deploy_alignment/data_augment/mini_lerobot:$PYTHONPATH"

python receive_and_convert.py --config config_server.local.yaml --once
```

**6c. 持续监控模式**

```bash
python receive_and_convert.py --config config_server.local.yaml
# 每 30 秒扫描一次新数据，自动转换
```

输出示例：

```
R1 Data Receiver & LeRobot Converter
============================================================
  Mode:         watch (every 30s)
  Data root:    /home/nvidia/r1_data
  Save root:    /home/nvidia/lerobot_data
============================================================

============================================================
Processing repo_id: fold_shirt
  Directory: /home/nvidia/r1_data/fold_shirt
============================================================
  Found 3 episode(s)
  VALID: episode_0.hdf5 (287 frames)
  VALID: episode_1.hdf5 (312 frames)
  VALID: episode_2.hdf5 (256 frames)
  Running converter: ...
  Converted 3 episode(s) → /home/nvidia/lerobot_data/fold_shirt/fold_shirt_lerobot
```

### Step 7 — 使用 LeRobot 数据集进行微调 (5090)

转换后的 LeRobot 数据集位于：

```
/home/nvidia/lerobot_data/fold_shirt/fold_shirt_lerobot/
```

可以直接用该路径作为训练数据源，配合 OpenPI / LeRobot 训练框架进行模型微调。

---

## 文件清单

```
train_deploy_alignment/collection/
├── README.md                                    # 本文档
├── galaxea/
│   ├── collect_r1_demo.py                       # R1 采集客户端（Jetson 运行）
│   ├── config_client.yaml                       # 客户端配置模板
│   └── upload_to_server.sh                      # rsync 上传脚本
└── server/
    ├── receive_and_convert.py                   # 服务端数据转换器（5090 运行）
    └── config_server.yaml                       # 服务端配置模板
```

---

## 常见问题

### Q: 如何验证采集的数据是否正确？

```bash
# 在 Jetson 上检查 HDF5 内容
python3 -c "
import h5py, numpy as np
f = h5py.File('/home/nvidia/r1_data/fold_shirt/episode_0.hdf5', 'r')
print('Keys:', list(f.keys()))
print('qpos shape:', f['/observations/qpos'].shape)
print('action shape:', f['/action'].shape)
print('First qpos:', f['/observations/qpos'][0])
print('Last qpos:', f['/observations/qpos'][-1])
f.close()
"

# 检查视频帧数与 HDF5 帧数一致
ffprobe -v quiet -select_streams v:0 -count_packets \
  -show_entries stream=nb_read_packets -of csv=p=0 \
  /home/nvidia/r1_data/fold_shirt/video/cam_high/episode_0.mp4
```

### Q: 录制过程中出现 "Warning: joint positions unchanged" 怎么办？

这是正常的保护性警告。如果你在录制过程中暂停拖拽（思考下一步动作），关节位置会暂时不变。如果持续超过 100 帧（约 3 秒），系统会给出提示。这不影响数据保存。

### Q: 如何更改相机对应的训练名称？

采集时固定使用 `cam_high` / `cam_left_wrist` / `cam_right_wrist` 作为相机名。这些名称与 OpenPI 训练 payload 中的 `top_head` / `hand_left` / `hand_right` 的映射关系在 `data_augment/features.json` 中定义。

### Q: 5090 服务器端转换失败怎么办？

常见原因：
1. **mini_lerobot 未安装或不在 PYTHONPATH 中** → 按 Step 6 设置环境变量
2. **视频帧数与 HDF5 帧数不匹配** → 检查录制是否被异常中断
3. **HDF5 文件损坏** → 重新录制该 episode
4. **磁盘空间不足** → LeRobot 数据集约等于 HDF5 + 视频原始大小

查看详细错误：
```bash
cd /path/to/train_deploy_alignment
PYTHONPATH="$(pwd)/data_augment/mini_lerobot:$PYTHONPATH" \
python data_augment/convert_h5_lerobot.py \
  /home/nvidia/r1_data /home/nvidia/lerobot_data fold_shirt \
  --prompt "fold the shirt" --max-workers 4
```

### Q: 如何为不同任务管理数据？

建议每个任务使用不同的 `task.name`：

```yaml
# 叠衣服任务
task:
  name: "fold_shirt"
  prompt: "fold the shirt"

# 擦桌子任务
task:
  name: "wipe_table"
  prompt: "wipe the table"
```

每个任务的数据会存在独立子目录下，互不干扰。

### Q: 网络断开时数据会丢失吗？

不会。数据**先在 Jetson 本地存储**，然后才上传。如果网络中断：
1. HDF5 + 视频已安全存储在 Jetson 上
2. 上传失败不会影响已保存的数据
3. 恢复网络后重新执行 `./upload_to_server.sh <task_name>` 即可补传

---

## 性能参考

| 阶段 | 时间参考 | 说明 |
|------|---------|------|
| HDF5 存储 (300帧) | ~1s | 仅写入关节数据，不含图片 |
| MP4 视频编码 (300帧, 3路) | 4-8s (Jetson) | 取决于 Jetson 硬件编码器 |
| rsync 上传 (300帧, 300MB, 1Gbps LAN) | ~20-50s | 瓶颈在 Jetson 磁盘 I/O |
| HDF5 → LeRobot 转换 (300帧, 5090) | ~10-30s | 包含视频重编码 + parquet 生成 |

典型每 episode 数据量：200-500MB（含 3 路视频）。

---

## 与训练/推理的对齐

本采集流水线与推理系统严格对齐：

| 项目 | 推理 (`galaxea_inference_openpi_temporal_smoothing.py`) | 采集 (`collect_r1_demo.py`) |
|------|------|------|
| State 维度 | 14-D (7+7) | 14-D (7+7) |
| 相机名称 | `cam_high`, `cam_left_wrist`, `cam_right_wrist` | 相同 |
| Payload 映射 | `top_head`, `hand_left`, `hand_right` | 相同 (通过 features.json) |
| JPEG 编解码 | `jpeg_mapping()` 模拟 | `jpeg_mapping()` 相同处理 |
| Gripper 来源 | HDAS feedback + 可选独立 gripper topic | 相同 |
| ROS 订阅模式 | deque + 时间戳同步 | 相同 |
