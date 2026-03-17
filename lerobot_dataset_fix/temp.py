#!/usr/bin/env python
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
从原始数据重新计算 meta/episodes_stats.jsonl。

不依赖现有 stats 文件：逐 episode 读取 parquet 与视频，计算各特征的 min/max/mean/std/count，
再写入 meta/episodes_stats.jsonl。用于 stats 损坏或需要重算时。

使用方式:

  # 指定 repo_id（会使用 HF 缓存或已下载数据）
  python -m lerobot.scripts.fix_dataset_episodes_stats --repo-id=lerobot/your_dataset

  # 指定本地数据集根目录（stats 缺失或损坏也可用：会写占位文件通过加载，再从数据重算并覆盖）
  python -m lerobot.scripts.fix_dataset_episodes_stats --repo-id=lerobot/your_dataset --root=/path/to/dataset

  # 先备份再重算
  python -m lerobot.scripts.fix_dataset_episodes_stats --repo-id=lerobot/your_dataset --backup

  # 单线程
  python -m lerobot.scripts.fix_dataset_episodes_stats --repo-id=lerobot/your_dataset --num-workers=0
"""

import argparse
import shutil
from pathlib import Path

import jsonlines

from lerobot.common.constants import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.datasets.utils import EPISODES_PATH, EPISODES_STATS_PATH, load_info
from lerobot.common.datasets.v21.convert_stats import convert_stats


def _create_placeholder_episodes_stats(root: Path) -> None:
    """
    在 root 下创建占位 episodes_stats.jsonl，仅用于让 LeRobotDataset 能完成 load_metadata。
    不依赖现有（可能损坏的）stats，仅根据 meta/info.json 和 meta/episodes.jsonl 生成最小合法结构。
    占位格式需满足 aggregate_stats/_assert_type_and_shape：count 为 shape (1,)，image 类特征 min/max/mean/std 为 (3,1,1)。
    """
    info = load_info(root)
    with jsonlines.open(root / EPISODES_PATH, "r") as reader:
        episodes = sorted(list(reader), key=lambda x: x["episode_index"])
    features = info["features"]
    placeholder_stats = {}
    for key in features:
        # count 必须是 list 才能被 cast 成 shape (1,) 的 ndarray，标量会变成 0 维触发 ValueError
        if "image" in key:
            # _assert_type_and_shape 要求 image 类特征的 min/max/mean/std 为 (3, 1, 1)
            placeholder_stats[key] = {
                "min": [[[0.0]], [[0.0]], [[0.0]]],
                "max": [[[0.0]], [[0.0]], [[0.0]]],
                "mean": [[[0.0]], [[0.0]], [[0.0]]],
                "std": [[[0.0]], [[0.0]], [[0.0]]],
                "count": [0],
            }
        else:
            placeholder_stats[key] = {
                "min": [0.0],
                "max": [0.0],
                "mean": [0.0],
                "std": [0.0],
                "count": [0],
            }
    stats_path = root / EPISODES_STATS_PATH
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonlines.open(stats_path, "w") as writer:
        for item in episodes:
            writer.write({"episode_index": item["episode_index"], "stats": placeholder_stats})
    print(f"已创建占位 stats 文件（共 {len(episodes)} 条），用于通过加载阶段，即将从数据重算并覆盖。")


def main():
    parser = argparse.ArgumentParser(
        description="从原始数据（parquet + 视频）重新计算 episodes_stats.jsonl，不依赖现有 stats 文件。"
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="HuggingFace 数据集 repo_id，例如 lerobot/your_dataset",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="本地数据集根目录。不指定则使用 HF 缓存目录。",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="计算每集 stats 时的并行 worker 数量，0 表示单线程。默认 4。",
    )
    parser.add_argument(
        "--backup",
        action="store_true",
        help="在覆盖前将原 episodes_stats.jsonl 备份为 episodes_stats.jsonl.bak",
    )
    args = parser.parse_args()

    root = Path(args.root) if args.root else None
    stats_path = (root / EPISODES_STATS_PATH) if root else None

    # 指定 --root 时：数据有问题需重算，不能依赖现有 stats。先删/备份旧文件，再写占位 stats 以便通过加载，加载后再删占位并由 convert_stats 从数据重算。
    if root is not None:
        if (root / EPISODES_STATS_PATH).is_file():
            sp = root / EPISODES_STATS_PATH
            if args.backup:
                backup_path = sp.with_suffix(sp.suffix + ".bak")
                shutil.copy2(sp, backup_path)
                print(f"已备份: {sp} -> {backup_path}")
            sp.unlink()
            print(f"已删除旧 stats 文件（将仅从数据重新计算）")
        _create_placeholder_episodes_stats(root)
        stats_path = root / EPISODES_STATS_PATH

    print(f"正在加载数据集: {args.repo_id}" + (f", root={args.root}" if args.root else ""))
    # 使用 pyav 解码视频，避免 torchcodec 依赖 FFmpeg 共享库失败（libavutil.so 等）
    dataset = LeRobotDataset(
        args.repo_id, root=args.root, episodes=None, video_backend="pyav"
    )

    # 加载后删除当前 stats（占位或旧文件），以便 convert_stats 从数据重算并写回
    stats_path = dataset.root / EPISODES_STATS_PATH
    if stats_path.is_file():
        if args.backup and root is None:
            backup_path = stats_path.with_suffix(stats_path.suffix + ".bak")
            shutil.copy2(stats_path, backup_path)
            print(f"已备份: {stats_path} -> {backup_path}")
        stats_path.unlink()
        if root is not None:
            print("已移除占位 stats，开始从原始数据重算。")

    print(
        f"共 {dataset.meta.total_episodes} 个 episode。"
        "正在从原始数据（parquet 表格 + 视频帧）重新计算每个 episode 的 min/max/mean/std/count..."
    )
    convert_stats(dataset, num_workers=args.num_workers)
    out_path = dataset.root / EPISODES_STATS_PATH
    print(f"已写入: {out_path}")
    print("episodes_stats 已从数据重新计算完成。")


if __name__ == "__main__":
    main()

# python -m lerobot.scripts.fix_dataset_episodes_stats --repo-id=lerobot/cr100_left_od_mp_byman_np --root=/path/to/你的数据集根目录
# 