import sys
import os
import shutil
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm
import cv2

# ============== 你原来的 ROS2 路径（谨慎：不要混 Python 3.10/3.12 ABI） ==============
# 如果你正在用 ROS2 Jazzy（python3.12），强烈建议删掉下面这行，避免 ABI 混用。
# sys.path.append("/home/x100/wh/ws/install/record_bag/local/lib/python3.10/dist-packages")
# os.environ['LD_LIBRARY_PATH'] = '/home/x100/wh/ws/install/record_bag/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

import rclpy
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, Info

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.robot_devices.robots.utils import make_robot
from datasets import Sequence, Value, Image,Features
from PIL import Image as PILImage



class Rosbag2LeRobotConverter:
    def __init__(self, bags_dir, output_dir, repo_id, task_description,
                 robot_type="CR100", fps=30, verbose=False):
        self.bags_dir = Path(bags_dir)
        self.output_dir = Path(output_dir) / repo_id
        self.repo_id = repo_id
        self.task_description = task_description
        self.verbose = verbose
        self.fps = fps
        self.robot = make_robot(robot_type)

        # Topic mapping
        self.topics = {
            "left_arm": "/cr100/left_arm_state",
            "left_hand": "/cr100/left_hand_state",
            "right_arm": "/cr100/right_arm_state",
            "right_hand": "/cr100/right_hand_state",
            "cam_high": "/camera_high/color/image_raw/compressed",
            "cam_low": "/camera_low/color/image_raw/compressed",
            "cam_left_wrist": "/camera/left/image_raw/compressed",
            "cam_right_wrist": "/camera/right/image_raw/compressed",
            "target_arm_command": "/cr100/dual_arm/online_joint_command",
            "target_right_hand": "/cr100/right_dexterous_hand_command",
            "target_left_hand": "/cr100/left_dexterous_hand_command",
        }
        self.topic_to_part = {v: k for k, v in self.topics.items()}

        
        #  left_shoulder_pan
        # - left_shoulder_lift
        # - left_elbow
        # - left_wrist_1
        # - left_wrist_2
        # - left_wrist_3
        # - left_gripper
        # - right_shoulder_pan
        # - right_shoulder_lift
        # - right_elbow
        # - right_wrist_1
        # - right_wrist_2
        # - right_wrist_3
        # - right_gripper

        # Joint definitions
        self.joint_config = {
            "left_arm": [
                "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
                "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint"
            ],
            "left_hand": [
                "left_thumb_proximal_joint", "left_thumb_metacarpal_joint", "left_index_proximal_joint",
                "left_middle_proximal_joint", "left_ring_proximal_joint", "left_pinky_proximal_joint"
            ],
            "right_arm": [
                "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
                "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"
            ],
            "right_hand": [
                "right_thumb_proximal_joint", "right_thumb_metacarpal_joint", "right_index_proximal_joint",
                "right_middle_proximal_joint", "right_ring_proximal_joint", "right_pinky_proximal_joint"
            ],
            "target_arm_command": [
                "left_shoulder_pan", "left_shoulder_lift", "left_elbow",
                "left_wrist_1", "left_wrist_2", "left_wrist_3", "left_gripper",
                "right_shoulder_pan", "right_shoulder_lift", "right_elbow",
                "right_wrist_1", "right_wrist_2", "right_wrist_3", "right_gripper"
            ],
            "target_right_hand": [
                "right_hand_joint_0", "right_hand_joint_1", "right_hand_joint_2",
                "right_hand_joint_3", "right_hand_joint_4", "right_hand_joint_5"
            ],
            "target_left_hand": [
                "left_hand_joint_0", "left_hand_joint_1", "left_hand_joint_2",
                "left_hand_joint_3", "left_hand_joint_4", "left_hand_joint_5"
            ],
        }

        self.all_joints = (
            self.joint_config["left_arm"] +
            self.joint_config["left_hand"] +
            self.joint_config["right_arm"] +
            self.joint_config["right_hand"]
        )

        self.camera_names = ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"]

        # State buffers
        self.latest_state = {k: None for k in self.topics.keys()}
        self.latest_timestamps = {k: 0 for k in self.latest_state}
        self.message_counters = {k: 0 for k in self.latest_state}

    def _get_features(self):
        features = {
            "action": Sequence(length=len(self.all_joints), feature=Value(dtype="float32")),
            "observation.state": Sequence(length=len(self.all_joints), feature=Value(dtype="float32")),
            "task": Value(dtype="string"),
        }
        for cam in self.camera_names:
            features[f"observation.images.{cam}"] = Image()
        print(features)
        return features

    def _extract_joints(self, msg, joint_names):
        if not hasattr(msg, "name") or not hasattr(msg, "position"):
            return np.zeros(len(joint_names), dtype=np.float32)

        current_map = dict(zip(msg.name, msg.position))
        positions = [float(current_map.get(name, 0.0)) for name in joint_names]
        return np.asarray(positions, dtype=np.float32)

    # ===================== 核心修改：CompressedImage 解码 =====================
    def _decode_compressed_image_to_rgb(self, msg):
        # msg: sensor_msgs/msg/CompressedImage
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)  # HWC BGR
        if bgr is None:
            raise ValueError(f"cv2.imdecode failed. format={getattr(msg,'format',None)} bytes={len(msg.data)}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb

    def convert(self):
        if self.output_dir.exists():
            shutil.rmtree(self.output_dir)
        features = Features(self._get_features())
        dataset = LeRobotDataset.create(
            repo_id=self.repo_id,
            robot=self.robot,
            fps=self.fps,
            root=self.output_dir,
            features=features,
        )
        # print("[DEBUG] real features:", dataset.features)

        bag_paths = sorted([p for p in self.bags_dir.iterdir() if p.is_dir()])
        print(f"Found {len(bag_paths)} bags: {[b.name for b in bag_paths]}")

        for episode_idx, bag_path in enumerate(bag_paths):
            print(f"\nProcessing episode {episode_idx}: {bag_path.name}")

            # Reset buffers
            self.latest_state = {k: None for k in self.latest_state}
            self.latest_timestamps = {k: 0 for k in self.latest_state}
            self.message_counters = {k: 0 for k in self.latest_state}

            storage_options = StorageOptions(uri=str(bag_path), storage_id="mcap")
            converter_options = ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
            reader = SequentialReader()
            reader.open(storage_options, converter_options)

            topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}

            # metadata
            info = Info()
            metadata = info.read_metadata(str(bag_path), "mcap")
            start_time = metadata.starting_time.nanoseconds
            duration = metadata.duration.nanoseconds
            dt_ns = int(1e9 / self.fps)

            current_frame_idx = 0

            pbar = tqdm(total=duration, unit="ns", desc=f"Processing {bag_path.name}", mininterval=0.5)

            def save_current_frame(frame_idx: int):
                sample_time = start_time + frame_idx * dt_ns
                frame = {}

                if self.verbose:
                    print(f"\n=== Frame #{frame_idx} at {(sample_time - start_time)/1e6:.2f} ms ===")
                    timestamps_ms = {}
                    for part in self.latest_timestamps:
                        ts = self.latest_timestamps[part]
                        diff = (ts - start_time) / 1e6
                        msg_count = self.message_counters[part]
                        timestamps_ms[part] = diff
                        print(f"  {part}: {diff:.2f} ms (message #{msg_count})")
                    if timestamps_ms:
                        min_part = min(timestamps_ms, key=timestamps_ms.get)
                        max_part = max(timestamps_ms, key=timestamps_ms.get)
                        max_diff = timestamps_ms[max_part] - timestamps_ms[min_part]
                        print(f"  → Max time diff: {max_diff:.2f} ms between '{min_part}' and '{max_part}'")

                # joints -> state/action
                all_positions = []
                for part in ["left_arm", "left_hand", "right_arm", "right_hand"]:
                    msg = self.latest_state[part]
                    if msg is None:
                        positions = np.zeros(len(self.joint_config[part]), dtype=np.float32)
                    else:
                        positions = self._extract_joints(msg, self.joint_config[part])
                    all_positions.extend(positions.tolist())

                state_vec = torch.tensor(all_positions, dtype=torch.float32)
                command_all_positions = []

                # -------- arms: target_arm_command = left7 + right7 --------
                arm_msg = self.latest_state.get("target_arm_command", None)
                arm_cfg = self.joint_config["target_arm_command"]  # 这里面是 left7 + right7 对应的 joint 名/索引配置

                if arm_msg is None:
                    arm_pos = np.zeros(len(arm_cfg), dtype=np.float32)
                else:
                    arm_pos = self._extract_joints(arm_msg, arm_cfg)

                # 假设固定就是 14 = 7 + 7
                left_arm_pos  = arm_pos[:7]
                right_arm_pos = arm_pos[7:14]

                # -------- hands --------
                left_hand_msg = self.latest_state.get("target_left_hand", None)
                left_hand_cfg = self.joint_config["target_left_hand"]
                if left_hand_msg is None:
                    left_hand_pos = np.zeros(len(left_hand_cfg), dtype=np.float32)
                else:
                    left_hand_pos = self._extract_joints(left_hand_msg, left_hand_cfg)

                right_hand_msg = self.latest_state.get("target_right_hand", None)
                right_hand_cfg = self.joint_config["target_right_hand"]
                if right_hand_msg is None:
                    right_hand_pos = np.zeros(len(right_hand_cfg), dtype=np.float32)
                else:
                    right_hand_pos = self._extract_joints(right_hand_msg, right_hand_cfg)

                # -------- final order: left_arm + left_hand + right_arm + right_hand --------
                command_all_positions.extend(left_arm_pos.tolist())
                command_all_positions.extend(left_hand_pos.tolist())
                command_all_positions.extend(right_arm_pos.tolist())
                command_all_positions.extend(right_hand_pos.tolist())

                action_vec = torch.tensor(command_all_positions, dtype=torch.float32)


                # 这里action和state是一样的，所以action和state都设置为state_vec
                # 原始的代码是frame["action"] = action_vec，frame["observation.state"] = state_vec
                frame["action"] = state_vec
                frame["observation.state"] = state_vec
                frame["task"] = self.task_description

                # images
                for cam in self.camera_names:
                    img = self.latest_state[cam]
                    if img is None:
                        img = np.zeros((480, 640, 3), dtype=np.uint8)
                    frame[f"observation.images.{cam}"] = PILImage.fromarray(img) 
                dataset.add_frame(frame)

            last_timestamp = start_time

            while reader.has_next():
                topic, data, timestamp = reader.read_next()
                last_timestamp = timestamp

                # tqdm 进度（正确写法：update 增量）
                pbar.update(max(0, timestamp - start_time - pbar.n))

                frame_idx = int((timestamp - start_time) // dt_ns)
                while frame_idx > current_frame_idx:
                    save_current_frame(current_frame_idx)
                    current_frame_idx += 1

                if topic in self.topic_to_part:
                    msg_type_str = topic_types.get(topic, None)
                    if msg_type_str is None:
                        continue

                    msg_type = get_message(msg_type_str)
                    msg = deserialize_message(data, msg_type)

                    part = self.topic_to_part[topic]
                    self.latest_timestamps[part] = timestamp
                    self.message_counters[part] += 1

                    if "cam" in part:
                        # ✅ CompressedImage 解码
                        try:
                            img = self._decode_compressed_image_to_rgb(msg)
                            if img.shape[:2] != (480, 640):
                                img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
                            self.latest_state[part] = img
                        except Exception as e:
                            print(f"Error processing image {part}: {e}")
                    else:
                        self.latest_state[part] = msg

            pbar.close()

            # 保存最后一帧所在区间
            last_frame_idx = int((last_timestamp - start_time) // dt_ns)
            while current_frame_idx <= last_frame_idx:
                save_current_frame(current_frame_idx)
                current_frame_idx += 1

            try:
                dataset.save_episode()
                print(f"Episode {episode_idx} saved.")
            except AssertionError as e:
                print("Error during save_episode (AssertionError). Checking generated files...")
                video_files = list(self.output_dir.rglob("*.mp4"))
                print(f"Found {len(video_files)} video files:")
                for f in video_files:
                    print(f" - {f.name}")
                raise e

        print(f"\nDataset saved to: {self.output_dir}")


if __name__ == "__main__":
    BAG_PATH = "/home/yjh/workspace/dataset_space/time_align/office_dataset_grap_and_open"
    OUTPUT_DIR = "/home/yjh/workspace/dataset_space/lerobot_v21/"
    REPO_ID = "cr100_open_door_office_dataset_grap_and_open"
    TASK_DESC = "cr100 open door grap and open"
    ROBOT_TYPE = "CR100"

    converter = Rosbag2LeRobotConverter(
        bags_dir=BAG_PATH,
        output_dir=OUTPUT_DIR,
        repo_id=REPO_ID,
        task_description=TASK_DESC,
        robot_type=ROBOT_TYPE,
        fps=30,
        verbose=False
    )
    converter.convert()
