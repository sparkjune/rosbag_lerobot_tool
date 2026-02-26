#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS2 Humble Bag -> LeRobot v2.1 Dataset Converter

使用 rosbags (纯 Python) 读取 bag，不依赖 rclpy / rosbag2_py，
因此不再受 Python 版本限制（Python 3.10 / 3.11 / 3.12 均可）。

安装依赖:
    pip install rosbags lerobot datasets numpy opencv-python tqdm Pillow

用法:
    python rosbag2lerobotv2_new.py \\
        --bags_dir /path/to/bags \\
        --output_dir /path/to/output \\
        --repo_id my_dataset \\
        --task "task description" \\
        [--fps 30] [--robot_type CR100] [--cameras cam_high cam_low ...] [--verbose]
"""

import sys
import shutil
import logging
import time
import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm
import cv2

# ── 使用 rosbags（纯 Python），彻底消除 rclpy 的 Python ABI 兼容问题 ──
try:
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
except ImportError:
    print("\n[错误] 缺少 rosbags 库，请执行:")
    print("    pip install rosbags\n")
    sys.exit(1)

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.robot_devices.robots.utils import make_robot
from PIL import Image as PILImage


# ═══════════════════════ 日志 ═══════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════ rosbags 兼容修复 ═══════════════════════

def safe_deserialize_cdr(typestore, rawdata, typename):
    """
    与 typestore.deserialize_cdr() 功能相同，但去掉了尾部字节的严格 assert。

    rosbags 0.11 的 deserialize_cdr 在反序列化完成后会执行:
        assert pos + 4 + 3 >= len(rawdata)
    某些 ROS2 Humble 序列化的消息尾部会有额外填充字节，导致该断言失败，
    但消息本身已正确反序列化。此函数跳过该断言。
    """
    little_endian = bool(rawdata[1])
    msgdef = typestore.get_msgdef(typename)
    func = msgdef.deserialize_cdr_le if little_endian else msgdef.deserialize_cdr_be
    message, pos = func(rawdata[4:], 0, msgdef.cls, typestore)
    return message


# ═══════════════════════ 工具函数 ═══════════════════════

def decode_compressed_image(data, target_h: int, target_w: int) -> np.ndarray:
    """CompressedImage.data -> RGB uint8 ndarray (H, W, 3)"""
    if isinstance(data, np.ndarray):
        np_arr = data.astype(np.uint8)
    else:
        np_arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("cv2.imdecode 解码失败")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != target_h or rgb.shape[1] != target_w:
        rgb = cv2.resize(rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return rgb


def extract_joints(msg, joint_names: list) -> np.ndarray:
    """从 JointState msg 中按 joint_names 顺序提取 position，缺失补 0"""
    if msg is None or not hasattr(msg, "name") or not hasattr(msg, "position"):
        return np.zeros(len(joint_names), dtype=np.float32)
    name_map = dict(zip(msg.name, msg.position))
    return np.array([float(name_map.get(n, 0.0)) for n in joint_names], dtype=np.float32)


# ═══════════════════════ 转换器 ═══════════════════════

class Rosbag2LeRobotConverter:
    """将 ROS2 Humble bag 批量转为 LeRobot v2.1 数据集"""

    # ── 默认 topic 映射 (CR100 双臂灵巧手) ──
    DEFAULT_TOPICS = {
        # 观测：关节状态
        "left_arm":          "/cr100/left_arm_state",
        "left_hand":         "/cr100/left_hand_state",
        "right_arm":         "/cr100/right_arm_state",
        "right_hand":        "/cr100/right_hand_state",
        # 观测：相机 (CompressedImage)
        "cam_high":          "/camera_high/color/image_raw/compressed",
        "cam_low":           "/camera_low/color/image_raw/compressed",
        "cam_left_wrist":    "/camera/left/image_raw/compressed",
        "cam_right_wrist":   "/camera/right/image_raw/compressed",
        # 动作：指令
        "target_arm_command":  "/cr100/dual_arm/online_joint_command",
        "target_right_hand":   "/cr100/right_dexterous_hand_command",
        "target_left_hand":    "/cr100/left_dexterous_hand_command",
    }

    # ── 关节定义 ──
    JOINT_CONFIG = {
        "left_arm": [
            "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
            "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        ],
        "left_hand": [
            "left_thumb_proximal_joint", "left_thumb_metacarpal_joint", "left_index_proximal_joint",
            "left_middle_proximal_joint", "left_ring_proximal_joint", "left_pinky_proximal_joint",
        ],
        "right_arm": [
            "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
            "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
        ],
        "right_hand": [
            "right_thumb_proximal_joint", "right_thumb_metacarpal_joint", "right_index_proximal_joint",
            "right_middle_proximal_joint", "right_ring_proximal_joint", "right_pinky_proximal_joint",
        ],
        "target_arm_command": [
            "left_shoulder_pan", "left_shoulder_lift", "left_elbow",
            "left_wrist_1", "left_wrist_2", "left_wrist_3", "left_gripper",
            "right_shoulder_pan", "right_shoulder_lift", "right_elbow",
            "right_wrist_1", "right_wrist_2", "right_wrist_3", "right_gripper",
        ],
        "target_right_hand": [
            "right_hand_joint_0", "right_hand_joint_1", "right_hand_joint_2",
            "right_hand_joint_3", "right_hand_joint_4", "right_hand_joint_5",
        ],
        "target_left_hand": [
            "left_hand_joint_0", "left_hand_joint_1", "left_hand_joint_2",
            "left_hand_joint_3", "left_hand_joint_4", "left_hand_joint_5",
        ],
    }

    ALL_CAMERA_NAMES = ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"]
    STATE_PARTS  = ["left_arm", "left_hand", "right_arm", "right_hand"]
    IMG_H, IMG_W = 480, 640

    def __init__(
        self,
        bags_dir: str,
        output_dir: str,
        repo_id: str,
        task_description: str,
        robot_type: str = "CR100",
        fps: int = 30,
        cameras: list = None,
        verbose: bool = False,
    ):
        self.bags_dir = Path(bags_dir)
        self.output_dir = Path(output_dir) / repo_id
        self.repo_id = repo_id
        self.task_description = task_description
        self.fps = fps
        self.verbose = verbose

        if verbose:
            logging.getLogger().setLevel(logging.DEBUG)

        # 机器人对象（LeRobot v2.1 需要）
        self.robot = make_robot(robot_type)

        # 使用的相机列表（通过 --cameras 指定，默认全部 4 个）
        self.active_cameras = cameras if cameras else list(self.ALL_CAMERA_NAMES)

        # 根据 active_cameras 裁剪 robot 的 cameras 配置，使 features 保持一致
        if hasattr(self.robot, 'cameras'):
            cams_to_remove = [c for c in list(self.robot.cameras.keys()) if c not in self.active_cameras]
            for c in cams_to_remove:
                del self.robot.cameras[c]

        # rosbags 类型系统（纯 Python，支持 Humble 全部标准消息类型）
        self.typestore = get_typestore(Stores.ROS2_HUMBLE)

        # 反向映射: ros_topic_name -> part_name
        self.topics = dict(self.DEFAULT_TOPICS)
        self.topic_to_part = {v: k for k, v in self.topics.items()}

        # 观测状态全部关节名 (7+6+7+6=26)
        self.all_state_joints = []
        for part in self.STATE_PARTS:
            self.all_state_joints.extend(self.JOINT_CONFIG[part])

        # 复用空白图
        self._blank = np.zeros((self.IMG_H, self.IMG_W, 3), dtype=np.uint8)

    # ────────────── 发现 bag 目录 ──────────────
    def _find_bags(self) -> list:
        """在 bags_dir 下找所有合法 bag 子目录（含 metadata.yaml）"""
        bags = sorted([
            p for p in self.bags_dir.iterdir()
            if p.is_dir() and (p / "metadata.yaml").exists()
        ])
        if not bags:
            # fallback: 所有子目录
            bags = sorted([p for p in self.bags_dir.iterdir() if p.is_dir()])
        return bags

    # ────────────── 单 episode 转换 ──────────────
    def _convert_one_episode(self, bag_path: Path, dataset: LeRobotDataset, episode_idx: int):
        """读取一个 bag 并转为一个 episode 写入 dataset"""

        with Reader(bag_path) as reader:
            # rosbags 自动识别 mcap / db3，无需手动指定
            start_time = reader.start_time   # 纳秒
            duration = reader.duration        # 纳秒
            dt_ns = int(1e9 / self.fps)

            if duration <= 0:
                log.warning(f"Bag {bag_path.name} 时长为 0，跳过")
                return

            # 过滤：只读取我们关心的 topic
            topic_set = set(self.topics.values())
            connections = [c for c in reader.connections if c.topic in topic_set]

            if not connections:
                log.warning(f"Bag {bag_path.name} 中未找到匹配的 topic，跳过")
                return

            log.info(f"匹配到 {len(connections)} 个 topic, 时长 {duration/1e9:.1f}s")

            # ── 状态缓存 ──
            latest_state = {k: None for k in self.topics}
            latest_img_data = {c: None for c in self.active_cameras}
            decoded_img = {c: None for c in self.active_cameras}
            img_dirty = {c: False for c in self.active_cameras}

            if self.verbose:
                msg_counters = {k: 0 for k in self.topics}
                latest_ts = {k: 0 for k in self.topics}

            # ── 帧构建函数 ──
            def build_state_vec() -> np.ndarray:
                """observation.state: left_arm(7)+left_hand(6)+right_arm(7)+right_hand(6)=26"""
                parts = []
                for part in self.STATE_PARTS:
                    parts.append(extract_joints(latest_state[part], self.JOINT_CONFIG[part]))
                return np.concatenate(parts).astype(np.float32)

            def build_action_vec() -> np.ndarray:
                """action: left_arm(7)+left_hand(6)+right_arm(7)+right_hand(6)=26"""
                # 双臂指令 (14 = left_arm 7 + right_arm 7)
                arm_msg = latest_state.get("target_arm_command")
                arm_pos = extract_joints(arm_msg, self.JOINT_CONFIG["target_arm_command"])
                left_arm_action  = arm_pos[:7]
                right_arm_action = arm_pos[7:14]

                # 灵巧手指令
                left_hand_action = extract_joints(
                    latest_state.get("target_left_hand"),
                    self.JOINT_CONFIG["target_left_hand"],
                )
                right_hand_action = extract_joints(
                    latest_state.get("target_right_hand"),
                    self.JOINT_CONFIG["target_right_hand"],
                )

                # 拼接顺序与 state 一致
                return np.concatenate([
                    left_arm_action, left_hand_action,
                    right_arm_action, right_hand_action,
                ]).astype(np.float32)

            def get_cam_rgb(cam: str) -> np.ndarray:
                """获取相机最新 RGB（延迟解码：只在取用时才解码一次）"""
                if latest_img_data[cam] is None:
                    return self._blank
                if img_dirty[cam] or decoded_img[cam] is None:
                    decoded_img[cam] = decode_compressed_image(
                        latest_img_data[cam], self.IMG_H, self.IMG_W
                    )
                    img_dirty[cam] = False
                return decoded_img[cam]

            def save_current_frame(frame_idx: int):
                """组装并保存一帧"""
                if self.verbose:
                    sample_t = start_time + frame_idx * dt_ns
                    log.debug(f"Frame #{frame_idx}  t={(sample_t - start_time)/1e6:.1f}ms")
                    for p, ts in latest_ts.items():
                        log.debug(f"  {p}: {(ts - start_time)/1e6:.1f}ms (#{msg_counters[p]})")

                state_vec = build_state_vec()
                frame = {
                    "action":            state_vec.copy(),  # 将 state 复制给 action（不需要时注释本行，取消下一行注释）
                    # "action":            build_action_vec(),
                    "observation.state": state_vec,
                    "task":              self.task_description,
                }
                for cam in self.active_cameras:
                    frame[f"observation.images.{cam}"] = PILImage.fromarray(get_cam_rgb(cam))

                dataset.add_frame(frame)

            # ── 主循环：按时间顺序读消息，固定 fps 采样 ──
            current_frame_idx = 0
            last_timestamp = start_time

            pbar = tqdm(
                total=duration, unit="ns",
                desc=f"Ep {episode_idx} ({bag_path.name})",
                mininterval=0.5,
            )

            for connection, timestamp, rawdata in reader.messages(connections=connections):
                last_timestamp = timestamp

                # 进度条
                elapsed_ns = timestamp - start_time
                progress = elapsed_ns - pbar.n
                if progress > 0:
                    pbar.update(progress)

                # 时间推进 → 补写已跨过的采样帧
                frame_idx = int(elapsed_ns // dt_ns)
                while frame_idx > current_frame_idx:
                    save_current_frame(current_frame_idx)
                    current_frame_idx += 1

                # 反序列化（纯 Python，无 C 扩展依赖；使用安全版本绕过尾部字节断言）
                msg = safe_deserialize_cdr(self.typestore, rawdata, connection.msgtype)

                part = self.topic_to_part.get(connection.topic)
                if part is None:
                    continue

                if self.verbose:
                    latest_ts[part] = timestamp
                    msg_counters[part] += 1

                # 相机：缓存原始数据，延迟解码
                if part in self.active_cameras:
                    try:
                        latest_img_data[part] = msg.data
                        img_dirty[part] = True
                    except Exception as e:
                        log.warning(f"缓存相机 {part} 图像失败: {e}")
                else:
                    # 关节状态 / 指令
                    latest_state[part] = msg

            pbar.close()

            # 保存尾部帧
            last_frame_idx = int((last_timestamp - start_time) // dt_ns)
            while current_frame_idx <= last_frame_idx:
                save_current_frame(current_frame_idx)
                current_frame_idx += 1

        # 保存 episode（reader 已关闭）
        dataset.save_episode()
        log.info(f"Episode {episode_idx} 完成 ({current_frame_idx} 帧)")

    # ────────────── 主入口 ──────────────
    def convert(self):
        """执行完整的批量转换"""
        if self.output_dir.exists():
            log.warning(f"输出目录已存在，将清除: {self.output_dir}")
            shutil.rmtree(self.output_dir)

        log.info(f"使用相机: {self.active_cameras}")

        dataset = LeRobotDataset.create(
            repo_id=self.repo_id,
            robot=self.robot,
            fps=self.fps,
            root=self.output_dir,
        )

        bag_paths = self._find_bags()
        if not bag_paths:
            log.error(f"在 {self.bags_dir} 下未找到 bag 目录!")
            return

        log.info(f"共发现 {len(bag_paths)} 个 bag: {[b.name for b in bag_paths]}")

        t0 = time.time()
        for ep_idx, bag_path in enumerate(bag_paths):
            log.info(f"\n{'='*50}")
            log.info(f"Episode {ep_idx}/{len(bag_paths)-1}: {bag_path.name}")
            log.info(f"{'='*50}")
            try:
                self._convert_one_episode(bag_path, dataset, ep_idx)
            except Exception as e:
                log.error(f"Episode {ep_idx} ({bag_path.name}) 失败: {e}")
                import traceback
                traceback.print_exc()
                raise

        elapsed = time.time() - t0
        log.info(f"\n转换完成! {len(bag_paths)} 个 episode, 耗时 {elapsed:.1f}s")
        log.info(f"数据集保存于: {self.output_dir}")


# ═══════════════════════ CLI ═══════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="ROS2 Humble Bag -> LeRobot v2.1 数据集转换工具 (纯 Python, 无 rclpy 依赖)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
安装:
  pip install rosbags lerobot datasets numpy opencv-python tqdm Pillow

示例:
  python %(prog)s \\
      --bags_dir  /data/rosbags/task_open_door \\
      --output_dir /data/lerobot_datasets \\
      --repo_id   cr100_open_door \\
      --task      "cr100 open door"

  # 指定只用 3 个相机（排除 cam_low）
  python %(prog)s \\
      --bags_dir /data/rosbags \\
      --output_dir /data/lerobot \\
      --repo_id my_task --task "my task" \\
      --cameras cam_high cam_left_wrist cam_right_wrist
        """,
    )
    parser.add_argument("--bags_dir",    type=str, required=True,
                        help="包含多个 bag 子目录的父目录")
    parser.add_argument("--output_dir",  type=str, required=True,
                        help="LeRobot 数据集输出父目录 (数据写入 output_dir/repo_id/)")
    parser.add_argument("--repo_id",     type=str, required=True,
                        help="数据集名称 (repo_id)")
    parser.add_argument("--task",        type=str, required=True,
                        help="任务描述字符串")
    parser.add_argument("--robot_type",  type=str, default="CR100",
                        help="机器人类型 (默认: CR100)")
    parser.add_argument("--fps",         type=int, default=30,
                        help="目标采样帧率 (默认: 30)")
    parser.add_argument("--cameras",     type=str, nargs="+",
                        default=["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"],
                        help="使用的相机列表 (默认: cam_high cam_low cam_left_wrist cam_right_wrist)")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="输出详细调试信息")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    converter = Rosbag2LeRobotConverter(
        bags_dir=args.bags_dir,
        output_dir=args.output_dir,
        repo_id=args.repo_id,
        task_description=args.task,
        robot_type=args.robot_type,
        fps=args.fps,
        cameras=args.cameras,
        verbose=args.verbose,
    )
    converter.convert()
