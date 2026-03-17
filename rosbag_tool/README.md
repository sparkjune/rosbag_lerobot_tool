# ROS2 Bag 工具合集

本仓库提供了一组用于 **处理、对齐、转换、修复和分析 ROS2 bag（mcap）** 的实用脚本，方便在标定、回放和问题排查时快速操作数据。

## 目录结构

- `align_bag.py`：对齐 bag 中各话题消息时间戳（对齐到图像时间）。
- `replay_bag.py`：回放 bag，联动显示多路图像 + 双臂 + 双手关节曲线，并打印每帧的时间戳对齐情况。
- `convert_bag.py`：使用 `rosbags-convert` 将原始 bag 转换为 ROS2 mcap（版本 5）。
- `fix_metadata.py`：修复 bag 目录下 `metadata.yaml` 中的版本号、QoS 等字段。
- `topic_statistics.py`：统计指定话题的频率、时间间隔（max/min delta 等）。
- `bag/`：示例数据目录  
  - `test_bag/`：原始 bag  
  - `test_bag_align/`：对齐后的 bag

## 环境准备

1. Python 3.x
2. 已安装并配置好 ROS2（含 `rosbag2_py`、`rclpy` 等）。
3. 可能用到的第三方依赖：
   - 回放/可视化：`opencv-python`, `matplotlib`, `numpy`, `cv_bridge`
   - 转换：`rosbags`（提供 `rosbags-convert` 命令）

示例安装（按需选择）：

```bash
pip install opencv-python matplotlib numpy rosbags tqdm
```

> 注意：`cv_bridge` 一般通过 ROS2 提供或源码编译，不通过 pip 安装。

---

## 脚本说明与用法

### 1️⃣ 对齐脚本：`align_bag.py`

**功能**：
- 以图像话题为参考，对齐同一帧中各个话题（图像、手臂、手）的时间戳。
- 支持可选是否“重建帧时间戳”。

**用法**：

```bash
python3 align_bag.py /path/to/input_bag --output /path/to/output_bag
# 可选参数：
# --rebuild_ts true|false   是否重建帧时间戳，默认 false
```

对齐结果会写入新的 bag 目录（例如 `/path/to/input_bag_aligned`）。

---

### 2️⃣ 回放脚本：`replay_bag.py`

**功能**：
- 从 mcap bag 中读取：
  - 图像话题：
    - `/camera/left/image_raw`
    - `/camera/right/image_raw`
    - `/camera_high/color/image_raw`
    - `/camera_low/color/image_raw`
  - 关节状态话题：
    - `/cr100/left_arm_state`, `/cr100/right_arm_state`
    - `/cr100/left_hand_state`, `/cr100/right_hand_state`
- 按时间轴同步播放：右侧四路图像，左侧 2×(Arm+Hand) 关节曲线。
- 终端输出每帧各话题时间戳，并打印该帧 **最大时间戳差距**，用于检查对齐效果。

**用法**：

```bash
python3 replay_bag.py --bag_file /path/to/bag
```

---

### 3️⃣ 转换脚本：`convert_bag.py`

**功能**：
- 使用 `rosbags-convert` 将原始 bag（如 `.bag` 文件）转换为 ROS2 mcap（版本 5）。

**用法**：

```bash
python3 convert_bag.py --input /path/to/input.bag --output /path/to/output_bag_dir
```

脚本会：
- 检查输入文件是否存在；
- 如果输出目录已存在，会先删除后再转换；
- 调用 `rosbags-convert --src ... --dst ... --dst-version 5` 完成转换。

---

### 4️⃣ 元数据修复脚本：`fix_metadata.py`

**功能**：
- 针对某个 `metadata.yaml` 进行修复，主要包括：
  - 将 `version: 9` 改为 `version: 5`；
  - 删除 `type_description_hash` 字段；
  - 将复杂的 `offered_qos_profiles` 列表压缩成 `offered_qos_profiles: ""`，避免兼容性问题。

**用法**：

```bash
python3 fix_metadata.py --bag /path/to/bag/metadata.yaml
```

如果有多份 bag，可以自己写一个小脚本循环调用本工具。

---

### 5️⃣ 话题统计脚本：`topic_statistics.py`

**功能**：
- 对指定话题计算：
  - 消息频率（Hz）；
  - 连续消息时间间隔的最大值 / 最小值（ms）；
  - 对应发生的帧索引，方便回溯问题帧。

**用法**：

```bash
python3 topic_statistics.py /path/to/bag
```

**输出示例**：

```text
话题: /camera/left/image_raw
  频率: 30.00 Hz
  最大时间间隔: 33.333 ms (帧 100 和帧 101 之间)
  最小时间间隔: 16.667 ms (帧 200 和帧 201 之间)
```

如需修改统计的话题列表，可在 `topic_statistics.py` 中编辑 `topics` 列表。

---

## 注意事项

- 默认假设 bag 使用 `mcap` 存储格式，如有变更请同步修改脚本中的 `storage_id`。
- 如果你手动修改过 bag 或 metadata，建议先用 `fix_metadata.py` 清理，再进行对齐/回放/统计。
- 日志中打印的“最大时间戳差距”可以用来判断对齐质量（例如是否小于 30ms）。