import subprocess
import shutil
from pathlib import Path
import os
import sys
import argparse

def main():
    parser = argparse.ArgumentParser(description="Convert ROS bag files to a different format.")
    parser.add_argument("--input", required=True, help="Path to the input bag file.")
    parser.add_argument("--output", required=True, help="Path to the output directory.")
    args = parser.parse_args()

    input_bag = Path(args.input).absolute()
    output_bag = Path(args.output).absolute()

    print(f"当前工作目录: {os.getcwd()}")
    print(f"输入文件: {input_bag}")
    print(f"输出目录: {output_bag}")

    # 检查输入文件
    if not input_bag.exists():
        print(f"错误: 输入文件不存在: {input_bag}")
        sys.exit(1)

    # 清理旧的输出目录
    if output_bag.exists():
        print(f"清理旧的输出目录: {output_bag}")
        shutil.rmtree(output_bag)

    print(f"开始转换...")

    # 构建命令
    cmd = [
        "rosbags-convert",
        "--src", str(input_bag),
        "--dst", str(output_bag),
        "--dst-version", "5"
    ]

    print(f"执行命令: {' '.join(cmd)}")

    try:
        # 执行转换
        subprocess.run(cmd, check=True)
        print("\n转换成功!")
        print(f"ROS2 bag已保存到: {output_bag}")
    except subprocess.CalledProcessError as e:
        print(f"\n转换失败: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print("\n错误: 找不到 rosbags-convert 命令")
        print("请确保已安装 rosbags 包: pip install rosbags")
        sys.exit(1)

if __name__ == "__main__":
    main()
