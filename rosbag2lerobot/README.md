## 使用说明：将 ROS2 bag 转换为 LeRobot 数据集（CR100）

本文档整理了在本仓库中启用 CR100 机器人配置、并使用 `rosbag2lerobot_v2.py` 将 ROS2 `.mcap` 包批量转换为 LeRobot 数据集的完整步骤。

### 前置准备

1. 克隆 lerobot 仓库，并切换到指定提交（如需与当前说明一致）：
    - 提交：`0cf864870cf29f4738d3ade893e6fd13fbd7cdb5`
2. 将脚本 `rosbag2lerobot_v2.py` 放入路径：`lerobot/lerobot/scripts/`。

### 启用 CR100 机器人配置

在文件 `../lerobot/lerobot/common/robot_devices/robots/configs.py` 中添加如下代码（注册并定义 CR100 的电机与相机配置）：

@RobotConfig.register_subclass("CR100")
@dataclass
class CR100RobotConfig(ManipulatorRobotConfig):
    # Specific to CR100, LeRobot comes with default calibration files. Assuming the motors have been
    # properly assembled, no manual calibration step is expected. If you need to run manual calibration,
    # simply update this path to ".cache/calibration/cr100"
    calibration_dir: str = ".cache/calibration/cr100_default"

    # /!\ FOR SAFETY, READ THIS /!\
    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a list that is the same length as
    # the number of motors in your follower arms.
    # For Aloha, for every goal position request, motor rotations are capped at 5 degrees by default.
    # When you feel more confident with teleoperation or running the policy, you can extend
    # this safety limit and even removing it by setting it to `null`.
    # Also, everything is expected to work safely out-of-the-box, but we highly advise to
    # first try to teleoperate the grippers only (by commenting out the rest of the motors in this yaml),
    # then to gradually add more motors (by uncommenting), until you can teleoperate both arms fully
    max_relative_target: int | None = 5

    leader_arms: dict[str, MotorsBusConfig] = field(
        default_factory=lambda: {
            "left": DynamixelMotorsBusConfig(
                # window_x
                port="/dev/ttyDXL_leader_left",
                motors={
                    # name: (index, model)
                    "left_shoulder_pitch_joint": [1, "xm430-w350"],
                    "left_shoulder_roll_joint": [2, "xm430-w350"],
                    "left_shoulder_yaw_joint": [3, "xm430-w350"],
                    "left_elbow_joint": [4, "xm430-w350"],
                    "left_wrist_roll_joint": [5, "xm430-w350"],
                    "left_wrist_pitch_joint": [6, "xm430-w350"],
                    "left_wrist_yaw_joint": [7, "xl430-w250"],
                    # "right_shoulder_pitch_joint": [1, "xm430-w350"],
                    # "right_shoulder_roll_joint": [2, "xm430-w350"],
                    # "right_shoulder_yaw_joint": [3, "xm430-w350"],
                    # "right_elbow_joint": [4, "xm430-w350"],
                    # "right_wrist_roll_joint": [5, "xm430-w350"],
                    # "right_wrist_pitch_joint": [6, "xm430-w350"],
                    # "right_wrist_yaw_joint": [7, "xl430-w250"],
                    "left_thumb_proximal_joint": [2, "xm430-w350"],
                    "left_thumb_metacarpal_joint": [1, "xm430-w350"],
                    "left_index_proximal_joint": [3, "xm430-w350"],
                    "left_middle_proximal_joint": [4, "xm430-w350"],
                    "left_ring_proximal_joint": [5, "xm430-w350"],
                    "left_pinky_proximal_joint": [6, "xm430-w350"],
                    # "right_thumb_proximal_joint": [2, "xm430-w350"],
                    # "right_thumb_metacarpal_joint": [1, "xm430-w350"],
                    # "right_index_proximal_joint": [3, "xm430-w350"],
                    # "right_middle_proximal_joint": [4, "xm430-w350"],
                    # "right_ring_proximal_joint": [5, "xm430-w350"],
                    # "right_pinky_proximal_joint": [6, "xm430-w350"],
                },
            ),
            "right": DynamixelMotorsBusConfig(
                # window_x
                port="/dev/ttyDXL_leader_right",
                motors={
                    # name: (index, model)
                    # "left_shoulder_pitch_joint": [1, "xm430-w350"],
                    # "left_shoulder_roll_joint": [2, "xm430-w350"],
                    # "left_shoulder_yaw_joint": [3, "xm430-w350"],
                    # "left_elbow_joint": [4, "xm430-w350"],
                    # "left_wrist_roll_joint": [5, "xm430-w350"],
                    # "left_wrist_pitch_joint": [6, "xm430-w350"],
                    # "left_wrist_yaw_joint": [7, "xl430-w250"],
                    "right_shoulder_pitch_joint": [1, "xm430-w350"],
                    "right_shoulder_roll_joint": [2, "xm430-w350"],
                    "right_shoulder_yaw_joint": [3, "xm430-w350"],
                    "right_elbow_joint": [4, "xm430-w350"],
                    "right_wrist_roll_joint": [5, "xm430-w350"],
                    "right_wrist_pitch_joint": [6, "xm430-w350"],
                    "right_wrist_yaw_joint": [7, "xl430-w250"],
                    # "left_thumb_proximal_joint": [2, "xm430-w350"],
                    # "left_thumb_metacarpal_joint": [1, "xm430-w350"],
                    # "left_index_proximal_joint": [3, "xm430-w350"],
                    # "left_middle_proximal_joint": [4, "xm430-w350"],
                    # "left_ring_proximal_joint": [5, "xm430-w350"],
                    # "left_pinky_proximal_joint": [6, "xm430-w350"],
                    "right_thumb_proximal_joint": [2, "xm430-w350"],
                    "right_thumb_metacarpal_joint": [1, "xm430-w350"],
                    "right_index_proximal_joint": [3, "xm430-w350"],
                    "right_middle_proximal_joint": [4, "xm430-w350"],
                    "right_ring_proximal_joint": [5, "xm430-w350"],
                    "right_pinky_proximal_joint": [6, "xm430-w350"],
                },
            ),
        }
    )

    follower_arms: dict[str, MotorsBusConfig] = field(
        default_factory=lambda: {
            "left": DynamixelMotorsBusConfig(
                port="/dev/ttyDXL_follower_left",
                motors={
                    # name: (index, model)
                    "left_shoulder_pitch_joint": [1, "xm430-w350"],
                    "left_shoulder_roll_joint": [2, "xm430-w350"],
                    "left_shoulder_yaw_joint": [3, "xm430-w350"],
                    "left_elbow_joint": [4, "xm430-w350"],
                    "left_wrist_roll_joint": [5, "xm430-w350"],
                    "left_wrist_pitch_joint": [6, "xm430-w350"],
                    "left_wrist_yaw_joint": [7, "xl430-w250"],
                    # "right_shoulder_pitch_joint": [1, "xm430-w350"],
                    # "right_shoulder_roll_joint": [2, "xm430-w350"],
                    # "right_shoulder_yaw_joint": [3, "xm430-w350"],
                    # "right_elbow_joint": [4, "xm430-w350"],
                    # "right_wrist_roll_joint": [5, "xm430-w350"],
                    # "right_wrist_pitch_joint": [6, "xm430-w350"],
                    # "right_wrist_yaw_joint": [7, "xl430-w250"],
                    "left_thumb_proximal_joint": [2, "xm430-w350"],
                    "left_thumb_metacarpal_joint": [1, "xm430-w350"],
                    "left_index_proximal_joint": [3, "xm430-w350"],
                    "left_middle_proximal_joint": [4, "xm430-w350"],
                    "left_ring_proximal_joint": [5, "xm430-w350"],
                    "left_pinky_proximal_joint": [6, "xm430-w350"],
                    # "right_thumb_proximal_joint": [2, "xm430-w350"],
                    # "right_thumb_metacarpal_joint": [1, "xm430-w350"],
                    # "right_index_proximal_joint": [3, "xm430-w350"],
                    # "right_middle_proximal_joint": [4, "xm430-w350"],
                    # "right_ring_proximal_joint": [5, "xm430-w350"],
                    # "right_pinky_proximal_joint": [6, "xm430-w350"],
                },
            ),
            "right": DynamixelMotorsBusConfig(
                port="/dev/ttyDXL_follower_right",
                motors={
                    # name: (index, model)
                    # "left_shoulder_pitch_joint": [1, "xm430-w350"],
                    # "left_shoulder_roll_joint": [2, "xm430-w350"],
                    # "left_shoulder_yaw_joint": [3, "xm430-w350"],
                    # "left_elbow_joint": [4, "xm430-w350"],
                    # "left_wrist_roll_joint": [5, "xm430-w350"],
                    # "left_wrist_pitch_joint": [6, "xm430-w350"],
                    # "left_wrist_yaw_joint": [7, "xl430-w250"],
                    "right_shoulder_pitch_joint": [1, "xm430-w350"],
                    "right_shoulder_roll_joint": [2, "xm430-w350"],
                    "right_shoulder_yaw_joint": [3, "xm430-w350"],
                    "right_elbow_joint": [4, "xm430-w350"],
                    "right_wrist_roll_joint": [5, "xm430-w350"],
                    "right_wrist_pitch_joint": [6, "xm430-w350"],
                    "right_wrist_yaw_joint": [7, "xl430-w250"],
                    # "left_thumb_proximal_joint": [2, "xm430-w350"],
                    # "left_thumb_metacarpal_joint": [1, "xm430-w350"],
                    # "left_index_proximal_joint": [3, "xm430-w350"],
                    # "left_middle_proximal_joint": [4, "xm430-w350"],
                    # "left_ring_proximal_joint": [5, "xm430-w350"],
                    # "left_pinky_proximal_joint": [6, "xm430-w350"],
                    "right_thumb_proximal_joint": [2, "xm430-w350"],
                    "right_thumb_metacarpal_joint": [1, "xm430-w350"],
                    "right_index_proximal_joint": [3, "xm430-w350"],
                    "right_middle_proximal_joint": [4, "xm430-w350"],
                    "right_ring_proximal_joint": [5, "xm430-w350"],
                    "right_pinky_proximal_joint": [6, "xm430-w350"],
                },
            ),
        }
    )

    # Troubleshooting: If one of your IntelRealSense cameras freeze during
    # data recording due to bandwidth limit, you might need to plug the camera
    # on another USB hub or PCIe card.
    cameras: dict[str, CameraConfig] = field(
        default_factory=lambda: {
            "cam_high": IntelRealSenseCameraConfig(
                serial_number=128422271347,
                fps=30,
                width=640,
                height=480,
            ),
            "cam_low": IntelRealSenseCameraConfig(
                serial_number=130322270656,
                fps=30,
                width=640,
                height=480,
            ),
            "cam_left_wrist": IntelRealSenseCameraConfig(
                serial_number=218622272670,
                fps=30,
                width=640,
                height=480,
            ),
            "cam_right_wrist": IntelRealSenseCameraConfig(
                serial_number=130322272300,
                fps=30,
                width=640,
                height=480,
            ),
        }
    )

    mock: bool = False

### 修改工具函数以支持 CR100

在文件 `../lerobot/lerobot/common/robot_devices/robots/utils.py` 中：

1) 更新 import，加入 `CR100RobotConfig`：

将
```
from lerobot.common.robot_devices.robots.configs import (
    AlohaRobotConfig,
    KochBimanualRobotConfig,
    KochRobotConfig,
    LeKiwiRobotConfig,
    ManipulatorRobotConfig,
    MossRobotConfig,
    RobotConfig,
    So100RobotConfig,
    So101RobotConfig,
    StretchRobotConfig,
)
```
修改为
```
from lerobot.common.robot_devices.robots.configs import (
    AlohaRobotConfig,
    KochBimanualRobotConfig,
    KochRobotConfig,
    LeKiwiRobotConfig,
    ManipulatorRobotConfig,
    MossRobotConfig,
    RobotConfig,
    So100RobotConfig,
    So101RobotConfig,
    StretchRobotConfig,
    CR100RobotConfig
)
```

2) 在 `make_robot_config` 中加入 CR100 分支：

将原函数增加如下分支：
```
elif robot_type == "CR100":
    return CR100RobotConfig(**kwargs)
```

---

### 使用脚本 `rosbag2lerobot_v2.py`

脚本会遍历 `BAG_PATH` 下的所有 ROS2 bag 子目录（mcap 存储），并将每个 bag 转换为一个 episode，最终写入 LeRobot 数据集结构。

参数简介：

- `BAG_PATH`：ROS2 bag 文件夹路径（包含一个或多个 bag 子目录）。
    - 说明：若文件夹中含多个 bag，会自动排序并转换为多个 episode。
- `OUTPUT_DIR`：转换后数据的存储父目录（数据将写到 `OUTPUT_DIR/REPO_ID/`）。
- `REPO_ID`：数据仓库 id（数据集名称），例如 `cr100_open_door`。
- `TASK_DESC`：任务描述字符串。
- `ROBOT_TYPE`：机器人类别，这里使用 `CR100`。
- `fps`：目标采样帧率（默认 30）。
- `verbose`：日志输出开关（默认 `False`；设为 `True` 输出详细对齐与时间差日志）。

示例：

```
python lerobot/scripts/rosbag2lerobot_v2.py
```

或在代码中自定义参数：

```
converter = Rosbag2LeRobotConverter(
        bags_dir="/path/to/ros_bags",
        output_dir="/path/to/output/datasets",
        repo_id="cr100_open_door",
        task_description="cr100 open door",
        robot_type="CR100",
        fps=30,
        verbose=False,
)
converter.convert()
```

数据生成后目录结构示例：

```
OUTPUT_DIR/
    cr100_open_door/
        data/
        meta/
            info.json
            episodes.jsonl
            episodes_stats.jsonl
            tasks.jsonl
        videos/
```

### 可视化数据集

使用自带的可视化脚本：

```
python lerobot/scripts/visualize_dataset.py \
        --repo-id cr100_open_door \
        --root /home/x100/wh/lerobot/lerobot/datasets/cr100_open_door \
        --episode-index 0
```

注意：`--root` 支持两种用法（取决于生成数据时 `root` 的设置）：

- 若转换脚本里 `root=self.output_dir.parent`，则此处 `--root` 应为父目录（例如 `/home/.../lerobot/datasets`）。
- 若转换脚本里 `root=self.output_dir`，则此处 `--root` 应包含 `repo-id` 子目录（例如 `/home/.../lerobot/datasets/cr100_open_door`）。

### 常见问题

- 本地运行 `visualize_dataset.py` 时若出现 Hub 404，请确认 `--root` 指向本地数据实际位置，并与生成数据时的 `root` 一致。
- 若需要调试对齐与帧窗口划分，设置 `verbose=True` 可输出每帧的：帧号、各话题时间戳、消息序号以及最大时间差。

