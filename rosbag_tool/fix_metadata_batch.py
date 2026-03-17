#!/usr/bin/env python3
"""批量处理目录下所有 bag 子文件夹中的 metadata.yaml（Jazzy -> Humble 兼容）。"""
import argparse
from pathlib import Path

from fix_metadata import fix_metadata


def process_dataset_dir(root_dir: Path) -> None:
    root_dir = Path(root_dir).resolve()
    if not root_dir.is_dir():
        print(f"目录不存在或不是文件夹: {root_dir}")
        return

    meta_files = []
    for sub in sorted(root_dir.iterdir()):
        if sub.is_dir():
            meta = sub / "metadata.yaml"
            if meta.is_file():
                meta_files.append(meta)

    if not meta_files:
        print(f"在 {root_dir} 下未找到任何 bag 子文件夹中的 metadata.yaml")
        return

    print(f"找到 {len(meta_files)} 个 metadata.yaml，开始处理...")
    for p in meta_files:
        fix_metadata(p)
    print("全部处理完成。")


def main():
    parser = argparse.ArgumentParser(
        description="批量修复目录下所有 bag 子文件夹中的 metadata（Jazzy 转 Humble 兼容）。"
    )
    parser.add_argument(
        "dir",
        nargs="?",
        default="/home/yjh/workspace/dataset_space/origin/tep",
        help="数据集根目录，其下每个子文件夹视为一个 bag（默认: dataset_20260205）",
    )
    args = parser.parse_args()
    process_dataset_dir(args.dir)


if __name__ == "__main__":
    main()
