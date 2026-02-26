#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LeRobot 2.1 数据集“停滞段”删除工具（方案B：活跃关节数 active_count）：

目标：
- 你要删的是“红框那种：长时间几乎不动/只有极少关节微动”的停滞段。
- 不再用 max(|Δ|) 或 L2 来判定，而是：
    每步统计“活跃关节数” active_count = count(|Δj| > per_joint_eps)
  当 active_count <= max_active_joints 且连续达到 min_idle_len 帧 → 判为停滞段
  删除策略：删整段但保留边界帧（推荐）
    保留段首帧 + 段末帧，其余全删

判定只用双臂(14维：左臂7+右臂7)，但保留帧时仍保留完整 observation/state/action(26维等)。

用法示例：
  python dedup_lerobot_dataset_active_count.py \
      --input  /path/to/lerobot_dataset \
      --output /path/to/lerobot_remove_stop \
      --per_joint_eps 1e-4 \
      --max_active_joints 1 \
      --min_idle_len 12 \
      --pad 2 \
      --fps 30

依赖：
  pip install datasets numpy tqdm pyarrow opencv-python
  (可选) 系统安装 ffmpeg（优先用 ffmpeg，支持 AV1 等编码）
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
# 核心：方案B（活跃关节数）检测停滞段 + 删整段保留边界帧
# ============================================================
def build_keep_mask_by_active_count_runs(
    arm_seq: np.ndarray,            # [T,14]
    per_joint_eps: float = 1e-4,    # 单关节“算动了”的阈值
    max_active_joints: int = 1,     # 活跃关节数 <= 该值，认为“基本没动”
    min_idle_len: int = 12,         # 连续多少帧“基本没动”才判定为停滞段
    pad: int = 2,                   # 停滞段前后扩展多少帧（吞掉边界抖动）
    keep_boundary: bool = True,     # True: 只删中间，保留段首段尾；False: 整段全删（不推荐）
):
    """
    返回:
      keep: [T] bool，True=保留帧
      segments: 检测到的停滞段（帧索引区间）列表 [(fs, fe), ...]，包含端点
      active_count_stats: dict（用于日志）
    """
    T = int(arm_seq.shape[0])
    keep = np.ones(T, dtype=bool)
    segments = []

    if T <= 1:
        stats = {
            "min": 0, "max": 0, "mean": 0.0, "median": 0.0,
            "per_joint_eps": float(per_joint_eps),
            "max_active_joints": int(max_active_joints),
        }
        return keep, segments, stats

    # 1) 每步增量 delta: [T-1,14]
    delta = arm_seq[1:] - arm_seq[:-1]
    abs_delta = np.abs(delta)

    # 2) 每步活跃关节数：active_count[t] = count(|Δj| > per_joint_eps)
    active_count = np.sum(abs_delta > float(per_joint_eps), axis=1).astype(np.int32)  # [T-1]

    # 3) “基本没动”的 step：活跃关节数很少
    idle_step = active_count <= int(max_active_joints)  # [T-1]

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

        # step run 长度 -> 帧长度约 +1
        run_len_steps = e - s + 1
        run_len_frames = run_len_steps + 1

        # 太短的不处理，避免误伤短暂停顿
        if run_len_frames < int(min_idle_len):
            continue

        # step s..e 对应帧大致为 [s, e+1]
        fs = max(0, int(s) - int(pad))
        fe = min(T - 1, int(e + 1) + int(pad))

        segments.append((fs, fe))

        # 5) 删除策略：删整段但保留边界帧（推荐）
        if keep_boundary:
            if fe - fs >= 2:
                keep[fs + 1:fe] = False
        else:
            keep[fs:fe + 1] = False

    # 统计信息（方便你调参）
    stats = {
        "min": int(active_count.min()) if active_count.size else 0,
        "max": int(active_count.max()) if active_count.size else 0,
        "mean": float(active_count.mean()) if active_count.size else 0.0,
        "median": float(np.median(active_count)) if active_count.size else 0.0,
        "per_joint_eps": float(per_joint_eps),
        "max_active_joints": int(max_active_joints),
    }
    return keep, segments, stats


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


def _filter_video_ffmpeg(input_video_path: Path, output_video_path: Path, kept_frame_indices: list, fps: int = 30):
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

    kept_set = set(int(x) for x in kept_frame_indices)
    if not kept_set:
        return False

    output_video_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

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

        all_frames = sorted(tmpdir.glob("frame_*.png"))
        kept_frames = []

        for frame_path in all_frames:
            m = re.search(r"frame_(\d+)\.png$", frame_path.name)
            if not m:
                continue
            ffmpeg_id = int(m.group(1))   # 1-based
            frame_idx = ffmpeg_id - 1     # 转 0-based
            if frame_idx in kept_set:
                kept_frames.append(frame_path)
            else:
                frame_path.unlink()

        if not kept_frames:
            return False

        kept_frames = sorted(kept_frames)
        for new_idx, frame_path in enumerate(kept_frames):
            new_path = tmpdir / f"kept_{new_idx:06d}.png"
            frame_path.rename(new_path)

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


def _filter_video_opencv(input_video_path: Path, output_video_path: Path, kept_frame_indices: list, fps: int = 30):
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
    per_joint_eps: float = 1e-4,
    max_active_joints: int = 1,
    min_idle_len: int = 12,
    pad: int = 2,
    keep_boundary: bool = True,
    repo_id: str | None = None,
    fps: int = 30,
    debug_print_every: int = 50,
):
    """
    读取 LeRobot 数据集，按 episode 遍历：
      - 仅用双臂14维关节序列检测“停滞段”（活跃关节数）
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

    episodes_frames = _get_episode_frame_indices_from_hf(hf_dataset)
    num_old_episodes = len(episodes_frames)
    log.info("共 %d 个 episode", num_old_episodes)

    # 强制只用 observation.state / state，避免兜底到 action 造成误删
    state_col = None
    for col in ["observation.state", "state"]:
        if col in hf_dataset.column_names:
            state_col = col
            break
    if state_col is None:
        raise ValueError(f"找不到用于判定的 state 列（observation.state/state），可用列: {hf_dataset.column_names}")
    log.info("使用列 '%s' 进行停滞段判定（仅双臂14维，方案B active_count）", state_col)

    kept_indices = []
    kept_per_episode = defaultdict(list)  # old_ep -> list[(old_frame_idx, new_frame_idx_in_ep)]
    total_before = 0
    total_after = 0

    # 统计
    all_segments = 0
    all_deleted = 0
    active_min_list = []
    active_max_list = []
    active_mean_list = []
    active_med_list = []

    for old_ep_idx, global_indices in enumerate(tqdm(episodes_frames, desc="停滞段检测+删除(active_count)")):
        if not global_indices:
            continue

        total_before += len(global_indices)

        # 1) 收集本 episode 的 arm_seq（14维）与 old_frame_idx
        arm_seq = []
        old_frame_indices = []
        for global_idx in global_indices:
            row = hf_dataset[global_idx]
            state = row[state_col]
            arm = _get_arm_state(state)
            arm_seq.append(arm)

            if "frame_index" in row:
                old_frame_idx = int(row["frame_index"])
            else:
                old_frame_idx = int(global_idx)
            old_frame_indices.append(old_frame_idx)

        arm_seq = np.asarray(arm_seq, dtype=np.float64)

        # 2) 得到 keep_mask
        keep_mask, segments, stats = build_keep_mask_by_active_count_runs(
            arm_seq=arm_seq,
            per_joint_eps=per_joint_eps,
            max_active_joints=max_active_joints,
            min_idle_len=min_idle_len,
            pad=pad,
            keep_boundary=keep_boundary,
        )

        all_segments += len(segments)
        deleted_in_ep = int(np.sum(~keep_mask))
        all_deleted += deleted_in_ep

        active_min_list.append(stats["min"])
        active_max_list.append(stats["max"])
        active_mean_list.append(stats["mean"])
        active_med_list.append(stats["median"])

        # 3) 把保留帧映射回全局索引
        new_frame_idx_in_ep = 0
        for local_i, global_idx in enumerate(global_indices):
            if not keep_mask[local_i]:
                continue
            kept_indices.append(global_idx)
            kept_per_episode[old_ep_idx].append((old_frame_indices[local_i], new_frame_idx_in_ep))
            new_frame_idx_in_ep += 1
            total_after += 1

        # 日志：间隔打印（防止刷屏）
        if segments and (old_ep_idx % int(debug_print_every) == 0):
            log.info(
                "episode=%d per_joint_eps=%.1e max_active=%d segments=%s | active_count(min/med/mean/max)= (%d/%.1f/%.2f/%d)",
                old_ep_idx,
                float(per_joint_eps),
                int(max_active_joints),
                segments[:3],
                int(stats["min"]),
                float(stats["median"]),
                float(stats["mean"]),
                int(stats["max"]),
            )

    log.info("==============================================")
    log.info("停滞段删除完成（方案B active_count，仅双臂14维判定）")
    log.info("总帧数: %d -> %d", total_before, total_after)
    if total_before > 0:
        log.info("删除: %d 帧 (%.2f%%)", total_before - total_after, (total_before - total_after) / total_before * 100)
    log.info("检测到停滞段数: %d", all_segments)
    if active_mean_list:
        log.info(
            "active_count 统计(按 episode): min=%d  max=%d  mean=%.2f  median=%.2f",
            int(np.min(active_min_list)),
            int(np.max(active_max_list)),
            float(np.mean(active_mean_list)),
            float(np.median(active_med_list)),
        )
        log.info("参数: per_joint_eps=%.1e  max_active_joints=%d  min_idle_len=%d  pad=%d",
                 float(per_joint_eps), int(max_active_joints), int(min_idle_len), int(pad))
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

    old_to_new_ep = {}

    for old_global_idx in kept_indices:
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

            # 保留相对目录结构
            try:
                rel_path = video_file.relative_to(videos_src)
                rel_dir = rel_path.parent
            except ValueError:
                rel_dir = Path(".")

            # 解析 old episode id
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
                log.warning("视频对应的 episode 未出现在输出映射中: %s，跳过", video_file.name)
                continue

            new_ep_idx = old_to_new_ep[old_ep_idx]

            kept_frames = kept_per_episode.get(old_ep_idx, [])
            if not kept_frames:
                continue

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
        description="LeRobot 2.1 停滞段删除（方案B active_count）：仅用双臂14维判定，删整段但保留边界帧",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", "-i", required=True, help="LeRobot 数据集路径（含 meta/data 的目录）")
    parser.add_argument("--output", "-o", required=True, help="输出目录")

    # 方案B参数
    parser.add_argument("--per_joint_eps", type=float, default=1e-4,
                        help="单关节认为“动了”的阈值 |Δj| > per_joint_eps（默认 1e-4）")
    parser.add_argument("--max_active_joints", type=int, default=1,
                        help="活跃关节数 <= 该值时认为“基本没动”（默认 1）")
    parser.add_argument("--min_idle_len", type=int, default=12,
                        help="连续多少帧“基本没动”才认为是停滞段（默认 12）")
    parser.add_argument("--pad", type=int, default=2,
                        help="停滞段前后扩展多少帧（默认 2）")

    parser.add_argument("--keep_boundary", action="store_true",
                        help="启用：删整段但保留边界帧（默认启用）")
    parser.set_defaults(keep_boundary=True)

    parser.add_argument("--repo_id", default=None, help="输出数据集 repo_id（可选）")
    parser.add_argument("--fps", type=int, default=30, help="输出视频帧率（默认 30）")
    parser.add_argument("--debug_print_every", type=int, default=50,
                        help="每隔多少个 episode 打印一次 segments/统计（默认 50）")

    args = parser.parse_args()

    run_dedup(
        input_path=args.input,
        output_path=args.output,
        per_joint_eps=args.per_joint_eps,
        max_active_joints=args.max_active_joints,
        min_idle_len=args.min_idle_len,
        pad=args.pad,
        keep_boundary=args.keep_boundary,
        repo_id=args.repo_id,
        fps=args.fps,
        debug_print_every=args.debug_print_every,
    )


if __name__ == "__main__":
    main()