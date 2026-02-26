# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# LeRobot 2.1 数据集去重工具：按「左臂7 + 右臂7」关节角度判断重复帧并删除。

# 仅用双臂关节（左臂7 + 右臂7）做是否重复的判定；保存的每一帧仍是完整的 observation.state / action
# （左臂7 + 左手6 + 右臂7 + 右手6）。

# 此脚本会同时处理 parquet 数据和视频文件，使用 OpenCV 提取并保存去重后的视频帧。

# 用法:
#   python dedup_lerobot_dataset.py \\
#       --input  /path/to/lerobot_dataset \\
#       --output /path/to/lerobot_dedup \\
#       --threshold 1e-4

# 依赖: pip install datasets numpy tqdm pyarrow opencv-python
# """

# import argparse
# import json
# import logging
# import shutil
# from collections import defaultdict
# from pathlib import Path

# import cv2
# import numpy as np
# from tqdm import tqdm

# try:
#     from datasets import load_dataset
# except ImportError:
#     print("请安装 datasets: pip install datasets")
#     raise

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(message)s",
#     datefmt="%H:%M:%S",
# )
# log = logging.getLogger(__name__)

# # 状态顺序: 左臂7 + 左手6 + 右臂7 + 右手6
# # 仅用左臂(0:7) + 右臂(13:20) 做重复判定
# LEFT_ARM_START, LEFT_ARM_END = 0, 7
# RIGHT_ARM_START, RIGHT_ARM_END = 13, 20  # 7+6=13


# def _get_arm_state(state) -> np.ndarray:
#     """从 26 维 state 中取出左臂7 + 右臂7，用于比对。"""
#     if hasattr(state, "tolist"):
#         state = state.tolist()
#     state = np.asarray(state, dtype=np.float64)
#     left = state[LEFT_ARM_START:LEFT_ARM_END]
#     right = state[RIGHT_ARM_START:RIGHT_ARM_END]
#     return np.concatenate([left, right])


# def _arm_states_equal(a: np.ndarray, b: np.ndarray, threshold: float) -> bool:
#     """在给定阈值下，两个「臂部状态」(14 维) 是否视为一致。"""
#     if a is None or b is None:
#         return False
#     return bool(np.all(np.abs(a - b) <= threshold))


# def _load_hf_dataset(input_path: Path):
#     """从 LeRobot 数据集目录加载 HuggingFace Dataset（仅 parquet 数据）。"""
#     data_dir = input_path / "data"
#     if not data_dir.exists():
#         raise FileNotFoundError(f"找不到 data 目录: {data_dir}")
    
#     parquet_files = list(data_dir.glob("**/*.parquet"))
#     if not parquet_files:
#         raise FileNotFoundError(f"在 {data_dir} 下找不到 parquet 文件")
    
#     log.info("找到 %d 个 parquet 文件", len(parquet_files))
#     ds = load_dataset("parquet", data_files=[str(p) for p in parquet_files], split="train")
#     return ds


# def _get_episode_frame_indices_from_hf(hf_dataset):
#     """
#     从 HuggingFace Dataset 按 episode 分组得到每帧的全局索引。
#     返回: list of list — episodes[ep_id] = [global_idx0, global_idx1, ...] 按 frame_index 排序
#     """
#     n = len(hf_dataset)
#     if n == 0:
#         return []

#     if "episode_index" in hf_dataset.column_names:
#         ep_to_pairs = defaultdict(list)
#         for i in range(n):
#             ep_idx = int(hf_dataset["episode_index"][i])
#             frame_idx = int(hf_dataset["frame_index"][i]) if "frame_index" in hf_dataset.column_names else i
#             ep_to_pairs[ep_idx].append((frame_idx, i))
#         out = []
#         for ep_idx in sorted(ep_to_pairs.keys()):
#             pairs = ep_to_pairs[ep_idx]
#             pairs.sort(key=lambda x: x[0])
#             out.append([g for _, g in pairs])
#         return out

#     log.warning("未找到 episode_index 列，将整库视为 1 个 episode")
#     return [list(range(n))]


# def _filter_video_ffmpeg(
#     input_video_path: Path,
#     output_video_path: Path,
#     kept_frame_indices: list[int],
#     fps: int = 30,
# ):
#     """
#     使用 ffmpeg 命令行从视频中提取指定帧并保存为新视频。
#     支持 AV1 等各种编码格式。
    
#     Args:
#         input_video_path: 输入视频路径
#         output_video_path: 输出视频路径
#         kept_frame_indices: 要保留的帧索引列表（相对于该视频的帧索引）
#         fps: 输出视频帧率
#     """
#     import subprocess
#     import tempfile
    
#     if not input_video_path.exists():
#         log.warning("视频文件不存在: %s", input_video_path)
#         return False
    
#     if not kept_frame_indices:
#         return False
    
#     # 创建输出目录
#     output_video_path.parent.mkdir(parents=True, exist_ok=True)
    
#     # 方法：使用 ffmpeg 的 select 滤镜选择特定帧
#     # 构建 select 表达式: eq(n,0)+eq(n,5)+eq(n,10)+...
#     # 如果帧数太多，分批处理
    
#     kept_set = sorted(set(kept_frame_indices))
    
#     # 创建临时目录存放提取的帧
#     with tempfile.TemporaryDirectory() as tmpdir:
#         tmpdir = Path(tmpdir)
        
#         # 先用 ffmpeg 提取所有帧为图片
#         extract_cmd = [
#             "ffmpeg", "-y", "-i", str(input_video_path),
#             "-vsync", "0",
#             str(tmpdir / "frame_%06d.png")
#         ]
        
#         result = subprocess.run(extract_cmd, capture_output=True, text=True)
#         if result.returncode != 0:
#             log.warning("ffmpeg 提取帧失败: %s\n%s", input_video_path.name, result.stderr[-500:] if result.stderr else "")
#             return False
        
#         # 只保留需要的帧，删除其他帧
#         all_frames = sorted(tmpdir.glob("frame_*.png"))
#         kept_frames = []
#         for i, frame_path in enumerate(all_frames):
#             if i in kept_set:
#                 kept_frames.append(frame_path)
#             else:
#                 frame_path.unlink()  # 删除不需要的帧
        
#         if not kept_frames:
#             return False
        
#         # 重命名保留的帧为连续编号
#         for new_idx, frame_path in enumerate(kept_frames):
#             new_path = tmpdir / f"kept_{new_idx:06d}.png"
#             frame_path.rename(new_path)
        
#         # 用 ffmpeg 将帧合成视频
#         encode_cmd = [
#             "ffmpeg", "-y",
#             "-framerate", str(fps),
#             "-i", str(tmpdir / "kept_%06d.png"),
#             "-c:v", "libx264",  # 使用 H.264 编码（兼容性好）
#             "-pix_fmt", "yuv420p",
#             "-crf", "18",  # 高质量
#             str(output_video_path)
#         ]
        
#         result = subprocess.run(encode_cmd, capture_output=True, text=True)
#         if result.returncode != 0:
#             log.warning("ffmpeg 编码视频失败: %s\n%s", output_video_path.name, result.stderr[-500:] if result.stderr else "")
#             return False
    
#     return True


# def _filter_video_opencv(
#     input_video_path: Path,
#     output_video_path: Path,
#     kept_frame_indices: list[int],
#     fps: int = 30,
# ):
#     """
#     使用 OpenCV 从视频中提取指定帧并保存为新视频。
#     备选方案，当 ffmpeg 不可用时使用。
#     """
#     if not input_video_path.exists():
#         log.warning("视频文件不存在: %s", input_video_path)
#         return False
    
#     cap = cv2.VideoCapture(str(input_video_path))
#     if not cap.isOpened():
#         log.warning("无法打开视频: %s", input_video_path)
#         return False
    
#     width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
#     if not kept_frame_indices:
#         cap.release()
#         return False
    
#     output_video_path.parent.mkdir(parents=True, exist_ok=True)
    
#     fourcc = cv2.VideoWriter_fourcc(*'mp4v')
#     out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    
#     if not out.isOpened():
#         log.warning("无法创建输出视频: %s", output_video_path)
#         cap.release()
#         return False
    
#     kept_set = set(kept_frame_indices)
    
#     frame_idx = 0
#     written = 0
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         if frame_idx in kept_set:
#             out.write(frame)
#             written += 1
        
#         frame_idx += 1
    
#     cap.release()
#     out.release()
    
#     return written > 0


# def _check_ffmpeg_available():
#     """检查 ffmpeg 是否可用"""
#     import subprocess
#     try:
#         result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
#         return result.returncode == 0
#     except FileNotFoundError:
#         return False


# def _filter_video(
#     input_video_path: Path,
#     output_video_path: Path,
#     kept_frame_indices: list[int],
#     fps: int = 30,
#     use_ffmpeg: bool = True,
# ):
#     """
#     从视频中提取指定帧并保存为新视频。
#     优先使用 ffmpeg（支持 AV1），备选 OpenCV。
#     """
#     if use_ffmpeg:
#         return _filter_video_ffmpeg(input_video_path, output_video_path, kept_frame_indices, fps)
#     else:
#         return _filter_video_opencv(input_video_path, output_video_path, kept_frame_indices, fps)


# def run_dedup(
#     input_path: str,
#     output_path: str,
#     threshold: float = 1e-4,
#     repo_id: str | None = None,
#     fps: int = 30,
# ):
#     """
#     读取 LeRobot 数据集，按 episode 遍历，用「左臂7+右臂7」在阈值内判重并去重。
#     同时处理 parquet 数据和视频文件。
#     """
#     input_path = Path(input_path).resolve()
#     output_path = Path(output_path).resolve()

#     if not input_path.exists():
#         raise FileNotFoundError(f"输入路径不存在: {input_path}")

#     log.info("加载数据集: %s", input_path)
    
#     # 直接加载 parquet 数据
#     hf_dataset = _load_hf_dataset(input_path)
#     log.info("数据集共 %d 帧", len(hf_dataset))

#     # 获取 episode 分组
#     episodes_frames = _get_episode_frame_indices_from_hf(hf_dataset)
#     num_old_episodes = len(episodes_frames)
#     log.info("共 %d 个 episode", num_old_episodes)

#     # 确定 state 列名
#     state_col = None
#     for col in ["observation.state", "state", "action"]:
#         if col in hf_dataset.column_names:
#             state_col = col
#             break
#     if state_col is None:
#         raise ValueError(f"找不到 state 列，可用列: {hf_dataset.column_names}")
#     log.info("使用列 '%s' 进行去重判定", state_col)

#     # 按 episode 去重，收集要保留的全局索引
#     # 同时记录每个 episode 内保留的 frame_index（用于视频处理）
#     kept_indices = []  # 全局索引
#     kept_per_episode = defaultdict(list)  # old_ep -> list of (old_frame_idx, new_frame_idx)
#     total_before = 0
#     total_after = 0

#     # 统计信息
#     duplicate_run_lengths = []  # 记录连续重复帧的长度
#     max_diff_per_episode = []  # 每个 episode 的最大差值
    
#     for old_ep_idx, global_indices in enumerate(tqdm(episodes_frames, desc="去重处理")):
#         total_before += len(global_indices)
#         if not global_indices:
#             continue

#         prev_arm = None
#         new_frame_idx_in_ep = 0
#         current_dup_run = 0  # 当前连续重复帧数
#         ep_max_diff = 0.0
        
#         for global_idx in global_indices:
#             row = hf_dataset[global_idx]
#             state = row[state_col]
#             old_frame_idx = int(row["frame_index"]) if "frame_index" in row else global_idx
#             arm = _get_arm_state(state)
            
#             if prev_arm is not None:
#                 diff = np.max(np.abs(arm - prev_arm))
#                 ep_max_diff = max(ep_max_diff, diff)
            
#             if prev_arm is None or not _arm_states_equal(prev_arm, arm, threshold):
#                 # 记录之前的连续重复长度
#                 if current_dup_run > 0:
#                     duplicate_run_lengths.append(current_dup_run)
#                 current_dup_run = 0
                
#                 prev_arm = arm
#                 kept_indices.append(global_idx)
#                 kept_per_episode[old_ep_idx].append((old_frame_idx, new_frame_idx_in_ep))
#                 new_frame_idx_in_ep += 1
#                 total_after += 1
#             else:
#                 current_dup_run += 1
        
#         # episode 结束，记录最后一段重复
#         if current_dup_run > 0:
#             duplicate_run_lengths.append(current_dup_run)
#         max_diff_per_episode.append(ep_max_diff)

#     log.info("去重完成: 总帧数 %d -> %d (阈值=%.2e)", total_before, total_after, threshold)
    
#     # 打印详细统计
#     if duplicate_run_lengths:
#         log.info("=" * 50)
#         log.info("去重统计详情:")
#         log.info("  连续重复段数: %d", len(duplicate_run_lengths))
#         log.info("  最长连续重复: %d 帧", max(duplicate_run_lengths))
#         log.info("  平均连续重复: %.1f 帧", np.mean(duplicate_run_lengths))
#         log.info("  重复段长度分布:")
#         for length in [1, 2, 5, 10, 20, 50, 100]:
#             count = sum(1 for x in duplicate_run_lengths if x >= length)
#             if count > 0:
#                 log.info("    >= %d 帧: %d 段", length, count)
#     if max_diff_per_episode:
#         log.info("  各 episode 最大关节差值: min=%.6f, max=%.6f, mean=%.6f",
#                  min(max_diff_per_episode), max(max_diff_per_episode), np.mean(max_diff_per_episode))
#         log.info("  当前阈值: %.6f", threshold)
#         log.info("=" * 50)

#     # 创建输出目录
#     if output_path.exists():
#         log.warning("输出目录已存在，将删除: %s", output_path)
#         shutil.rmtree(output_path)
#     output_path.mkdir(parents=True, exist_ok=True)

#     # 筛选数据集
#     log.info("筛选并保存 parquet 数据...")
#     filtered_ds = hf_dataset.select(kept_indices)

#     # 重新计算 episode_index 和 frame_index
#     new_episode_indices = []
#     new_frame_indices = []
#     new_timestamps = []
    
#     current_new_ep = 0
#     current_frame_in_ep = 0
#     prev_old_ep = None
    
#     # 建立 old_ep -> new_ep 的映射
#     old_to_new_ep = {}
    
#     for new_idx, old_idx in enumerate(kept_indices):
#         old_ep = int(hf_dataset["episode_index"][old_idx])
        
#         if old_ep != prev_old_ep:
#             if prev_old_ep is not None:
#                 current_new_ep += 1
#             old_to_new_ep[old_ep] = current_new_ep
#             current_frame_in_ep = 0
#             prev_old_ep = old_ep
        
#         new_episode_indices.append(current_new_ep)
#         new_frame_indices.append(current_frame_in_ep)
#         new_timestamps.append(current_frame_in_ep / fps)
        
#         current_frame_in_ep += 1

#     num_new_episodes = current_new_ep + 1

#     # 更新列
#     filtered_ds = filtered_ds.remove_columns(["episode_index", "frame_index"])
#     filtered_ds = filtered_ds.add_column("episode_index", new_episode_indices)
#     filtered_ds = filtered_ds.add_column("frame_index", new_frame_indices)
    
#     if "timestamp" in filtered_ds.column_names:
#         filtered_ds = filtered_ds.remove_columns(["timestamp"])
#     filtered_ds = filtered_ds.add_column("timestamp", new_timestamps)

#     # 保存 parquet（按 episode 分片）
#     data_dir = output_path / "data"
#     data_dir.mkdir(parents=True, exist_ok=True)
    
#     for ep in tqdm(range(num_new_episodes), desc="保存 parquet"):
#         ep_indices = [i for i, e in enumerate(new_episode_indices) if e == ep]
#         if ep_indices:
#             ep_ds = filtered_ds.select(ep_indices)
#             ep_ds.to_parquet(data_dir / f"episode_{ep:06d}.parquet")

#     # 处理视频文件
#     videos_src = input_path / "videos"
#     if videos_src.exists():
#         log.info("处理视频文件...")
#         videos_dst = output_path / "videos"
#         videos_dst.mkdir(parents=True, exist_ok=True)
        
#         # 检查 ffmpeg 是否可用
#         use_ffmpeg = _check_ffmpeg_available()
#         if use_ffmpeg:
#             log.info("使用 ffmpeg 处理视频（支持 AV1 等编码）")
#         else:
#             log.warning("ffmpeg 不可用，使用 OpenCV 处理视频（可能不支持 AV1）")
        
#         # 找到所有视频文件，按 episode 和 camera 分组
#         video_files = list(videos_src.glob("**/*.mp4"))
#         log.info("找到 %d 个视频文件", len(video_files))
        
#         for video_file in tqdm(video_files, desc="处理视频"):
#             # 解析视频文件名，格式通常是 videos/cam_xxx/episode_000000.mp4
#             stem = video_file.stem
            
#             # 保留相对路径结构（如 cam_high/episode_000000.mp4）
#             try:
#                 rel_path = video_file.relative_to(videos_src)
#                 rel_dir = rel_path.parent  # 相机子目录，如 "cam_high"
#             except ValueError:
#                 rel_dir = Path(".")
            
#             # 尝试提取 episode 索引
#             old_ep_idx = None
#             if "episode_" in stem:
#                 try:
#                     ep_part = stem.split("episode_")[-1]
#                     old_ep_idx = int(ep_part.split("_")[0])
#                 except (ValueError, IndexError):
#                     pass
            
#             if old_ep_idx is None:
#                 # 尝试从文件名中的数字提取
#                 import re
#                 numbers = re.findall(r'\d+', stem)
#                 if numbers:
#                     old_ep_idx = int(numbers[-1])
            
#             if old_ep_idx is None or old_ep_idx not in old_to_new_ep:
#                 log.warning("无法确定视频 %s 的 episode，跳过", video_file.name)
#                 continue
            
#             new_ep_idx = old_to_new_ep[old_ep_idx]
            
#             # 获取该 episode 保留的帧索引
#             kept_frames = kept_per_episode.get(old_ep_idx, [])
#             if not kept_frames:
#                 continue
            
#             # 提取原始帧索引（视频内的帧号）
#             old_frame_indices = [old_fi for old_fi, _ in kept_frames]
            
#             # 构建输出文件名（保持相同的命名模式，但更新 episode 编号）
#             new_stem = stem
#             if "episode_" in stem:
#                 parts = stem.split("episode_")
#                 prefix = parts[0]
#                 suffix_parts = parts[1].split("_", 1)
#                 suffix = "_" + suffix_parts[1] if len(suffix_parts) > 1 else ""
#                 new_stem = f"{prefix}episode_{new_ep_idx:06d}{suffix}"
            
#             # 保留相机子目录结构
#             output_subdir = videos_dst / rel_dir
#             output_subdir.mkdir(parents=True, exist_ok=True)
#             output_video = output_subdir / f"{new_stem}.mp4"
            
#             # 提取并保存视频帧
#             success = _filter_video(video_file, output_video, old_frame_indices, fps, use_ffmpeg)
#             if not success:
#                 log.warning("处理视频失败: %s", video_file.name)
#     else:
#         log.info("未找到视频目录，跳过视频处理")

#     # 复制/更新 meta 目录
#     meta_src = input_path / "meta"
#     meta_dst = output_path / "meta"
#     if meta_src.exists():
#         shutil.copytree(meta_src, meta_dst)
        
#         # 更新 info.json
#         info_path = meta_dst / "info.json"
#         if info_path.exists():
#             with open(info_path, "r", encoding="utf-8") as f:
#                 info = json.load(f)
#             info["total_episodes"] = num_new_episodes
#             info["total_frames"] = len(kept_indices)
#             if repo_id:
#                 info["repo_id"] = repo_id
#             with open(info_path, "w", encoding="utf-8") as f:
#                 json.dump(info, f, indent=2)
        
#         # 更新 episodes.jsonl
#         episodes_jsonl = meta_dst / "episodes.jsonl"
#         if episodes_jsonl.exists():
#             with open(episodes_jsonl, "w", encoding="utf-8") as f:
#                 for ep in range(num_new_episodes):
#                     ep_frame_count = sum(1 for e in new_episode_indices if e == ep)
#                     ep_info = {"episode_index": ep, "length": ep_frame_count}
#                     f.write(json.dumps(ep_info) + "\n")

#     log.info("=" * 50)
#     log.info("去重完成!")
#     log.info("  输入: %d episode, %d 帧", num_old_episodes, total_before)
#     log.info("  输出: %d episode, %d 帧", num_new_episodes, total_after)
#     log.info("  删除: %d 帧 (%.1f%%)", total_before - total_after, 
#              (total_before - total_after) / total_before * 100 if total_before > 0 else 0)
#     log.info("  输出目录: %s", output_path)


# def main():
#     parser = argparse.ArgumentParser(
#         description="LeRobot 2.1 按双臂关节去重：仅用左臂7+右臂7判重，保存完整左臂+左手+右臂+右手",
#         formatter_class=argparse.RawDescriptionHelpFormatter,
#         epilog=__doc__,
#     )
#     parser.add_argument("--input", "-i", required=True, help="LeRobot 数据集路径（含 meta/data 的目录）")
#     parser.add_argument("--output", "-o", required=True, help="去重后数据集输出目录")
#     parser.add_argument(
#         "--threshold", "-t",
#         type=float,
#         default=1e-4,
#         help="双臂关节角度判同阈值，两帧各关节差均不超过此值则视为重复（默认 1e-4，约小数点后第4位）",
#     )
#     parser.add_argument("--repo_id", default=None, help="输出数据集 repo_id（默认从输入 meta 读取）")
#     parser.add_argument("--fps", type=int, default=30, help="输出视频帧率（默认 30）")
#     args = parser.parse_args()

#     run_dedup(
#         input_path=args.input,
#         output_path=args.output,
#         threshold=args.threshold,
#         repo_id=args.repo_id,
#         fps=args.fps,
#     )


# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LeRobot 2.1 数据集去重工具（升级版）：
按「双臂 14 维关节(左臂7 + 右臂7) 的运动量」检测“停滞段”，并采用：
A. 删整段但保留边界帧（推荐）：保留段首帧 + 段末帧，其余全删。

✅ 仅用双臂关节(14维)做停滞判定；保存的每一帧仍是完整的 observation.state / action（26维）。
✅ 同时处理 parquet 与视频文件（优先 ffmpeg，备选 OpenCV）。
✅ 修复 ffmpeg 抽帧的 1-based 编号问题（防止错位）。

用法:
  python dedup_lerobot_dataset_idle_runs.py \
      --input  /path/to/lerobot_dataset \
      --output /path/to/lerobot_dedup \
      --user_eps 1e-4 \
      --min_idle_len 12 \
      --pad 2 \
      --fps 30

依赖:
  pip install datasets numpy tqdm pyarrow opencv-python
  (可选) 系统安装 ffmpeg：支持 AV1 等编码
"""

import argparse
import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    print("请安装 datasets: pip install datasets")
    raise


# =========================
# 日志
# =========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# =========================
# 关节维度定义
# 状态顺序: 左臂7 + 左手6 + 右臂7 + 右手6 = 26
# 仅用左臂(0:7) + 右臂(13:20) 做停滞判定
# =========================
LEFT_ARM_START, LEFT_ARM_END = 0, 7
RIGHT_ARM_START, RIGHT_ARM_END = 13, 20  # 7+6=13


def _get_arm_state(state) -> np.ndarray:
    """从 26 维 state 中取出左臂7 + 右臂7(14维)，用于停滞段判定。"""
    if hasattr(state, "tolist"):
        state = state.tolist()
    state = np.asarray(state, dtype=np.float64)
    left = state[LEFT_ARM_START:LEFT_ARM_END]
    right = state[RIGHT_ARM_START:RIGHT_ARM_END]
    return np.concatenate([left, right])


def _load_hf_dataset(input_path: Path):
    """从 LeRobot 数据集目录加载 HuggingFace Dataset（仅 parquet 数据）。"""
    data_dir = input_path / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"找不到 data 目录: {data_dir}")

    parquet_files = list(data_dir.glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"在 {data_dir} 下找不到 parquet 文件")

    log.info("找到 %d 个 parquet 文件", len(parquet_files))
    ds = load_dataset("parquet", data_files=[str(p) for p in parquet_files], split="train")
    return ds


def _get_episode_frame_indices_from_hf(hf_dataset):
    """
    从 HuggingFace Dataset 按 episode 分组得到每帧的全局索引。
    返回: list of list — episodes[old_ep_id] = [global_idx0, global_idx1, ...] 按 frame_index 排序
    """
    n = len(hf_dataset)
    if n == 0:
        return []

    if "episode_index" in hf_dataset.column_names:
        ep_to_pairs = defaultdict(list)
        # 逐行读取（简单稳妥；如果数据超大，可以考虑批量化，但先保证正确）
        for i in range(n):
            ep_idx = int(hf_dataset["episode_index"][i])
            frame_idx = int(hf_dataset["frame_index"][i]) if "frame_index" in hf_dataset.column_names else i
            ep_to_pairs[ep_idx].append((frame_idx, i))

        out = []
        for ep_idx in sorted(ep_to_pairs.keys()):
            pairs = ep_to_pairs[ep_idx]
            pairs.sort(key=lambda x: x[0])
            out.append([g for _, g in pairs])
        return out

    log.warning("未找到 episode_index 列，将整库视为 1 个 episode")
    return [list(range(n))]


# ============================================================
# 核心：停滞段检测 + 删整段保留边界帧
# ============================================================
def build_keep_mask_by_idle_runs(
    arm_seq: np.ndarray,         # [T,14]
    user_eps: float = 1e-4,      # 用户给的“最小运动阈值”下限
    min_idle_len: int = 12,      # 连续多少帧“几乎不动”才认为是停滞段
    pad: int = 2,                # 停滞段前后扩展多少帧（吞掉边界抖动）
    keep_boundary: bool = True,  # True: 只删中间，保留段首段尾；False: 整段全删（不推荐）
    use_max_norm: bool = True,   # True: max(|Δ|)，False: L2
    adaptive: bool = True,       # True: 自适应 eps_move
    adaptive_q: float = 0.05,    # 自适应分位数
    adaptive_scale: float = 0.5  # eps_move = max(user_eps, quantile(d,q)*scale)
):
    """
    返回:
      keep: [T] bool，True=保留帧
      eps_move: 本 episode 实际使用的运动阈值
      segments: 检测到的停滞段（帧索引区间）列表 [(fs, fe), ...]，包含端点
    """
    T = int(arm_seq.shape[0])
    keep = np.ones(T, dtype=bool)
    segments = []

    if T <= 1:
        return keep, float(user_eps), segments

    # 1) 计算每一步运动量 d[t]（对应从 t-1 到 t 的变化），长度 T-1
    delta = arm_seq[1:] - arm_seq[:-1]
    if use_max_norm:
        d = np.max(np.abs(delta), axis=1)  # [T-1]
    else:
        d = np.linalg.norm(delta, axis=1)  # [T-1]

    # 2) 自适应阈值（更稳）
    if adaptive:
        qv = float(np.quantile(d, adaptive_q))
        eps_move = max(float(user_eps), qv * float(adaptive_scale))
    else:
        eps_move = float(user_eps)

    # 3) 标记“停滞 step”
    idle_step = d <= eps_move  # [T-1]

    # 4) 在 step 序列上找连续 True 的 run
    i = 0
    while i < len(idle_step):
        if not idle_step[i]:
            i += 1
            continue

        s = i
        while i < len(idle_step) and idle_step[i]:
            i += 1
        e = i - 1  # step run end

        # step run 长度 = e-s+1；对应帧数量约为 run_len+1
        run_len_steps = e - s + 1
        run_len_frames = run_len_steps + 1

        # 太短的停滞不处理，避免误伤短暂停顿
        if run_len_frames < int(min_idle_len):
            continue

        # step s..e 对应帧大致为 [s, e+1]
        fs = max(0, int(s) - int(pad))
        fe = min(T - 1, int(e + 1) + int(pad))

        segments.append((fs, fe))

        # 5) 删整段但保留边界帧（推荐）
        if keep_boundary:
            if fe - fs >= 2:
                keep[fs + 1:fe] = False
        else:
            keep[fs:fe + 1] = False

    return keep, eps_move, segments


# ============================================================
# 视频处理：优先 ffmpeg（支持 AV1），备选 OpenCV
# ============================================================
def _check_ffmpeg_available():
    """检查 ffmpeg 是否可用。"""
    import subprocess
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


def _filter_video_ffmpeg(
    input_video_path: Path,
    output_video_path: Path,
    kept_frame_indices: list,
    fps: int = 30,
):
    """
    使用 ffmpeg 从视频中提取指定帧并保存为新视频。
    注意：ffmpeg 抽帧命名 frame_%06d.png 默认从 1 开始编号，这里会修正为 0-based 对齐。
    """
    import subprocess
    import tempfile
    import re

    if not input_video_path.exists():
        log.warning("视频文件不存在: %s", input_video_path)
        return False

    if not kept_frame_indices:
        return False

    kept_set = set(int(x) for x in kept_frame_indices)

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # 1) 把所有帧抽成 png（vsync 0 保持原帧）
        extract_cmd = [
            "ffmpeg", "-y", "-i", str(input_video_path),
            "-vsync", "0",
            str(tmpdir / "frame_%06d.png")
        ]
        result = subprocess.run(extract_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            log.warning("ffmpeg 提取帧失败: %s\n%s",
                        input_video_path.name,
                        result.stderr[-500:] if result.stderr else "")
            return False

        # 2) 只保留需要的帧（注意：frame_000001.png 对应 frame_idx=0）
        all_frames = sorted(tmpdir.glob("frame_*.png"))
        kept_frames = []

        for frame_path in all_frames:
            m = re.search(r"frame_(\d+)\.png$", frame_path.name)
            if not m:
                continue
            ffmpeg_id = int(m.group(1))      # 1-based
            frame_idx = ffmpeg_id - 1        # 转 0-based
            if frame_idx in kept_set:
                kept_frames.append(frame_path)
            else:
                frame_path.unlink()

        if not kept_frames:
            return False

        # 3) 重命名为连续编号 kept_000000.png...
        kept_frames = sorted(kept_frames)
        for new_idx, frame_path in enumerate(kept_frames):
            new_path = tmpdir / f"kept_{new_idx:06d}.png"
            frame_path.rename(new_path)

        # 4) 合成视频（h264 兼容性最好）
        # encode_cmd = [
        #     "ffmpeg", "-y",
        #     "-framerate", str(int(fps)),
        #     "-i", str(tmpdir / "kept_%06d.png"),
        #     "-c:v", "libx264",
        #     "-pix_fmt", "yuv420p",
        #     "-crf", "18",
        #     str(output_video_path)
        # ]
        # encode_cmd = [
        #     "ffmpeg", "-y",
        #     "-framerate", str(fps),
        #     "-i", str(tmpdir / "kept_%06d.png"),

        #     # 固定 CFR，很多查看器/标注工具更稳
        #     "-r", str(fps),

        #     # 编码：AV1（SVT，速度快）
        #     "-c:v", "libsvtav1",
        #     "-pix_fmt", "yuv420p",

        #     # 质量：数值越大越小（类似 crf），30 左右通常够用
        #     "-crf", "30",

        #     # 关键：让随机访问不卡（每 1 秒一个关键帧）
        #     "-g", str(fps),
        #     "-keyint_min", str(fps),
        #     "-sc_threshold", "0",

        #     # mp4 头前置，有些工具加载更顺
        #     "-movflags", "+faststart",

        #     str(output_video_path)
        # ]
        encode_cmd = [
            "ffmpeg", "-y",
            "-framerate", str(fps),
            "-i", str(tmpdir / "kept_%06d.png"),
            "-r", str(fps),

            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",

            "-g", str(fps),
            "-keyint_min", str(fps),
            "-sc_threshold", "0",

            "-movflags", "+faststart",
            str(output_video_path)
        ]
        result = subprocess.run(encode_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            log.warning("ffmpeg 编码失败: %s\n%s",
                        output_video_path.name,
                        result.stderr[-500:] if result.stderr else "")
            return False

    return True


def _filter_video_opencv(
    input_video_path: Path,
    output_video_path: Path,
    kept_frame_indices: list,
    fps: int = 30,
):
    """使用 OpenCV 从视频中提取指定帧并保存为新视频（可能不支持 AV1）。"""
    if not input_video_path.exists():
        log.warning("视频文件不存在: %s", input_video_path)
        return False

    cap = cv2.VideoCapture(str(input_video_path))
    if not cap.isOpened():
        log.warning("无法打开视频: %s", input_video_path)
        return False

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    kept_set = set(int(x) for x in kept_frame_indices)
    if not kept_set:
        cap.release()
        return False

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video_path), fourcc, int(fps), (width, height))
    if not out.isOpened():
        log.warning("无法创建输出视频: %s", output_video_path)
        cap.release()
        return False

    frame_idx = 0
    written = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx in kept_set:
            out.write(frame)
            written += 1
        frame_idx += 1

    cap.release()
    out.release()
    return written > 0


def _filter_video(input_video_path: Path, output_video_path: Path, kept_frame_indices: list, fps: int, use_ffmpeg: bool):
    """统一入口：优先 ffmpeg，否则 OpenCV。"""
    if use_ffmpeg:
        return _filter_video_ffmpeg(input_video_path, output_video_path, kept_frame_indices, fps)
    return _filter_video_opencv(input_video_path, output_video_path, kept_frame_indices, fps)


# ============================================================
# 主流程
# ============================================================
def run_dedup(
    input_path: str,
    output_path: str,
    user_eps: float = 1e-4,
    min_idle_len: int = 12,
    pad: int = 2,
    keep_boundary: bool = True,
    use_max_norm: bool = True,
    adaptive: bool = True,
    adaptive_q: float = 0.05,
    adaptive_scale: float = 0.5,
    repo_id: str | None = None,
    fps: int = 30,
):
    """
    读取 LeRobot 数据集，按 episode 遍历：
      - 仅用双臂14维关节序列检测“停滞段”
      - 采用“删整段但保留边界帧”
      - 同步处理 parquet 与视频
    """
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    log.info("加载数据集: %s", input_path)
    hf_dataset = _load_hf_dataset(input_path)
    log.info("数据集共 %d 帧", len(hf_dataset))

    # episode 分组
    episodes_frames = _get_episode_frame_indices_from_hf(hf_dataset)
    num_old_episodes = len(episodes_frames)
    log.info("共 %d 个 episode", num_old_episodes)

    # 只允许用 observation.state / state（不要兜底到 action，避免误删）
    state_col = None
    for col in ["observation.state", "state"]:
        if col in hf_dataset.column_names:
            state_col = col
            break
    if state_col is None:
        raise ValueError(f"找不到用于判定的 state 列（observation.state/state），可用列: {hf_dataset.column_names}")
    log.info("使用列 '%s' 进行停滞段判定（仅双臂14维）", state_col)

    # 输出：保留的全局索引 + 每 episode 内保留的 old_frame_idx（用于视频）
    kept_indices = []
    kept_per_episode = defaultdict(list)  # old_ep -> list[(old_frame_idx, new_frame_idx_in_ep)]
    total_before = 0
    total_after = 0

    # 统计
    all_eps_moves = []
    all_segments = 0
    all_deleted = 0

    # 遍历每个 episode
    for old_ep_idx, global_indices in enumerate(tqdm(episodes_frames, desc="停滞段检测+删除")):
        if not global_indices:
            continue

        total_before += len(global_indices)

        # 1) 先收集本 episode 的 arm_seq（14维）与 old_frame_idx
        arm_seq = []
        old_frame_indices = []
        for global_idx in global_indices:
            row = hf_dataset[global_idx]
            state = row[state_col]
            arm = _get_arm_state(state)
            arm_seq.append(arm)

            # 你说 frame_index 是准确的，这里直接用它来对应视频帧
            if "frame_index" in row:
                old_frame_idx = int(row["frame_index"])
            else:
                old_frame_idx = int(global_idx)
            old_frame_indices.append(old_frame_idx)

        arm_seq = np.asarray(arm_seq, dtype=np.float64)

        # 2) 计算 keep_mask（删整段保留边界）
        keep_mask, eps_move, segments = build_keep_mask_by_idle_runs(
            arm_seq=arm_seq,
            user_eps=user_eps,
            min_idle_len=min_idle_len,
            pad=pad,
            keep_boundary=keep_boundary,
            use_max_norm=use_max_norm,
            adaptive=adaptive,
            adaptive_q=adaptive_q,
            adaptive_scale=adaptive_scale,
        )

        all_eps_moves.append(float(eps_move))
        all_segments += len(segments)

        # 统计删除数量
        deleted_in_ep = int(np.sum(~keep_mask))
        all_deleted += deleted_in_ep

        # 3) 把保留帧映射回全局索引
        new_frame_idx_in_ep = 0
        for local_i, global_idx in enumerate(global_indices):
            if not keep_mask[local_i]:
                continue
            kept_indices.append(global_idx)
            kept_per_episode[old_ep_idx].append((old_frame_indices[local_i], new_frame_idx_in_ep))
            new_frame_idx_in_ep += 1
            total_after += 1

        # 可选：打印某些 episode 的停滞段（避免刷屏）
        if segments and old_ep_idx % 50 == 0:
            log.info("episode=%d eps_move=%.3e segments=%s", old_ep_idx, eps_move, segments[:3])

    log.info("==============================================")
    log.info("停滞段删除完成（仅双臂14维判定）")
    log.info("总帧数: %d -> %d", total_before, total_after)
    if total_before > 0:
        log.info("删除: %d 帧 (%.2f%%)", total_before - total_after, (total_before - total_after) / total_before * 100)
    log.info("检测到停滞段数: %d", all_segments)
    if all_eps_moves:
        log.info("eps_move(实际阈值)统计: min=%.3e max=%.3e mean=%.3e",
                 min(all_eps_moves), max(all_eps_moves), float(np.mean(all_eps_moves)))
    log.info("==============================================")

    # 创建输出目录
    if output_path.exists():
        log.warning("输出目录已存在，将删除: %s", output_path)
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    # 筛选数据集
    log.info("筛选并保存 parquet 数据...")
    filtered_ds = hf_dataset.select(kept_indices)

    # 重建 episode_index / frame_index / timestamp
    new_episode_indices = []
    new_frame_indices = []
    new_timestamps = []

    current_new_ep = 0
    current_frame_in_ep = 0
    prev_old_ep = None

    # old_ep -> new_ep 映射（用于视频文件重命名）
    old_to_new_ep = {}

    for _, old_global_idx in enumerate(kept_indices):
        old_ep = int(hf_dataset["episode_index"][old_global_idx])

        if prev_old_ep is None or old_ep != prev_old_ep:
            if prev_old_ep is not None:
                current_new_ep += 1
            old_to_new_ep[old_ep] = current_new_ep
            current_frame_in_ep = 0
            prev_old_ep = old_ep

        new_episode_indices.append(current_new_ep)
        new_frame_indices.append(current_frame_in_ep)
        new_timestamps.append(current_frame_in_ep / float(fps))

        current_frame_in_ep += 1

    num_new_episodes = current_new_ep + 1

    # 更新列（先删再加，避免冲突）
    for col in ["episode_index", "frame_index", "timestamp"]:
        if col in filtered_ds.column_names:
            filtered_ds = filtered_ds.remove_columns([col])

    filtered_ds = filtered_ds.add_column("episode_index", new_episode_indices)
    filtered_ds = filtered_ds.add_column("frame_index", new_frame_indices)
    filtered_ds = filtered_ds.add_column("timestamp", new_timestamps)

    # 保存 parquet（按 episode 分片）
    data_dir = output_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    for ep in tqdm(range(num_new_episodes), desc="保存 parquet"):
        ep_indices = [i for i, e in enumerate(new_episode_indices) if e == ep]
        if ep_indices:
            ep_ds = filtered_ds.select(ep_indices)
            ep_ds.to_parquet(data_dir / f"episode_{ep:06d}.parquet")

    # 处理视频文件
    videos_src = input_path / "videos"
    if videos_src.exists():
        log.info("处理视频文件...")
        videos_dst = output_path / "videos"
        videos_dst.mkdir(parents=True, exist_ok=True)

        use_ffmpeg = _check_ffmpeg_available()
        if use_ffmpeg:
            log.info("使用 ffmpeg 处理视频（支持 AV1 等编码）")
        else:
            log.warning("ffmpeg 不可用，使用 OpenCV 处理视频（可能不支持 AV1）")

        video_files = list(videos_src.glob("**/*.mp4"))
        log.info("找到 %d 个视频文件", len(video_files))

        for video_file in tqdm(video_files, desc="处理视频"):
            stem = video_file.stem

            # 保留相对目录结构（cam_xxx/episode_000000.mp4）
            try:
                rel_path = video_file.relative_to(videos_src)
                rel_dir = rel_path.parent
            except ValueError:
                rel_dir = Path(".")

            # 从文件名提取 old_ep_idx（一般是 episode_000123）
            old_ep_idx = None
            if "episode_" in stem:
                try:
                    ep_part = stem.split("episode_")[-1]
                    old_ep_idx = int(ep_part.split("_")[0])
                except Exception:
                    old_ep_idx = None

            if old_ep_idx is None:
                log.warning("无法解析视频 episode: %s，跳过", video_file.name)
                continue

            if old_ep_idx not in old_to_new_ep:
                # 该 episode 可能被删空（极少见）或不在 kept_indices 中
                log.warning("视频对应的 episode 未出现在输出映射中: %s，跳过", video_file.name)
                continue

            new_ep_idx = old_to_new_ep[old_ep_idx]

            kept_frames = kept_per_episode.get(old_ep_idx, [])
            if not kept_frames:
                continue

            # 取“视频内帧号”（你说准确，不做坐标系转换）
            old_frame_indices = [old_fi for old_fi, _ in kept_frames]

            # 输出文件名：更新 episode 编号
            new_stem = stem
            if "episode_" in stem:
                parts = stem.split("episode_")
                prefix = parts[0]
                suffix_parts = parts[1].split("_", 1)
                suffix = "_" + suffix_parts[1] if len(suffix_parts) > 1 else ""
                new_stem = f"{prefix}episode_{new_ep_idx:06d}{suffix}"

            output_subdir = videos_dst / rel_dir
            output_subdir.mkdir(parents=True, exist_ok=True)
            output_video = output_subdir / f"{new_stem}.mp4"

            success = _filter_video(video_file, output_video, old_frame_indices, fps, use_ffmpeg)
            if not success:
                log.warning("处理视频失败: %s", video_file.name)
    else:
        log.info("未找到视频目录，跳过视频处理")

    # 复制/更新 meta
    meta_src = input_path / "meta"
    meta_dst = output_path / "meta"
    if meta_src.exists():
        shutil.copytree(meta_src, meta_dst)

        # 更新 info.json
        info_path = meta_dst / "info.json"
        if info_path.exists():
            with open(info_path, "r", encoding="utf-8") as f:
                info = json.load(f)
            info["total_episodes"] = int(num_new_episodes)
            info["total_frames"] = int(len(kept_indices))
            if repo_id:
                info["repo_id"] = repo_id
            with open(info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2, ensure_ascii=False)

        # 重写 episodes.jsonl（长度按输出计算）
        episodes_jsonl = meta_dst / "episodes.jsonl"
        if episodes_jsonl.exists():
            with open(episodes_jsonl, "w", encoding="utf-8") as f:
                for ep in range(num_new_episodes):
                    ep_frame_count = sum(1 for e in new_episode_indices if e == ep)
                    ep_info = {"episode_index": int(ep), "length": int(ep_frame_count)}
                    f.write(json.dumps(ep_info, ensure_ascii=False) + "\n")

    log.info("==============================================")
    log.info("去重完成!")
    log.info("  输入: %d episode, %d 帧", num_old_episodes, total_before)
    log.info("  输出: %d episode, %d 帧", num_new_episodes, total_after)
    if total_before > 0:
        log.info("  删除: %d 帧 (%.2f%%)", total_before - total_after, (total_before - total_after) / total_before * 100)
    log.info("  输出目录: %s", output_path)
    log.info("==============================================")


def main():
    parser = argparse.ArgumentParser(
        description="LeRobot 2.1 停滞段删除：仅用双臂14维判定，删整段但保留边界帧",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", required=True, help="LeRobot 数据集路径（含 meta/data 的目录）")
    parser.add_argument("--output", "-o", required=True, help="输出目录")

    # 关键参数
    parser.add_argument("--user_eps", type=float, default=1e-4,
                        help="运动阈值下限：d[t] <= eps_move 视为停滞（默认 1e-4）")
    parser.add_argument("--min_idle_len", type=int, default=12,
                        help="连续多少帧停滞才认为是停滞段（默认 12）")
    parser.add_argument("--pad", type=int, default=2,
                        help="停滞段前后扩展多少帧（默认 2）")
    parser.add_argument("--keep_boundary", action="store_true",
                        help="启用：删整段但保留边界帧（默认启用）")
    parser.set_defaults(keep_boundary=True)

    parser.add_argument("--use_l2", action="store_true",
                        help="使用 L2 范数作为运动量（默认用 max(|Δ|)）")

    # 自适应阈值
    parser.add_argument("--no_adaptive", action="store_true",
                        help="关闭自适应阈值（默认开启）")
    parser.add_argument("--adaptive_q", type=float, default=0.05,
                        help="自适应阈值分位数 q（默认 0.05）")
    parser.add_argument("--adaptive_scale", type=float, default=0.5,
                        help="eps_move = max(user_eps, quantile(d,q)*scale) 的 scale（默认 0.5）")

    # 其他
    parser.add_argument("--repo_id", default=None, help="输出数据集 repo_id（可选）")
    parser.add_argument("--fps", type=int, default=30, help="输出视频帧率（默认 30）")

    args = parser.parse_args()

    run_dedup(
        input_path=args.input,
        output_path=args.output,
        user_eps=args.user_eps,
        min_idle_len=args.min_idle_len,
        pad=args.pad,
        keep_boundary=args.keep_boundary,
        use_max_norm=(not args.use_l2),
        adaptive=(not args.no_adaptive),
        adaptive_q=args.adaptive_q,
        adaptive_scale=args.adaptive_scale,
        repo_id=args.repo_id,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()