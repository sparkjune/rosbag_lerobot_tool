#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 output 下的 rosbag (mcap) 中读取关节状态与命令主题，绘制时序图并保存为图片。

主题：
  - /cr100/left_arm_state   (7 DOF)
  - /cr100/right_arm_state  (7 DOF)
  - /cr100/left_arm/online_joint_command (left_command, 7 DOF)

数组下标与关节顺序一一对应。

依赖（无需安装 ROS2）：
  pip install mcap mcap-ros2-support matplotlib numpy

运行：
  python plot_joint_command.py --bag output/bag_20260226_193600
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 使用 mcap + mcap_ros2，无需 rclpy/ROS2
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

# 要可视化的主题（关节/命令）
TOPICS = [
    "/cr100/left_arm_state",
    "/cr100/right_arm_state",
    "/cr100/left_arm/online_joint_command",
]
JOINT_NAMES = [f"J{i+1}" for i in range(7)]
TITLE_MAP = {
    "/cr100/left_arm_state": "Left Arm State",
    "/cr100/right_arm_state": "Right Arm State",
    "/cr100/left_arm/online_joint_command": "Left Arm Command",
}
CMD_TOPIC = "/cr100/left_arm/online_joint_command"
LEFT_STATE_TOPIC = "/cr100/left_arm_state"


def find_mcap_file(bag_dir: Path) -> Path:
    """在 bag 目录下找到 .mcap 文件。"""
    mcap_files = list(bag_dir.glob("*.mcap"))
    if not mcap_files:
        raise FileNotFoundError(f"在 {bag_dir} 下未找到 .mcap 文件")
    return mcap_files[0]


def extract_field(msg, field: str, n_joints: int = 7):
    """从 JointState 中取指定字段（position/velocity/effort）的前 n_joints 个值，不足补 NaN。"""
    vals = getattr(msg, field, None)
    if vals is None or len(vals) == 0:
        return np.full(n_joints, np.nan)
    arr = np.array(vals, dtype=float)
    if len(arr) < n_joints:
        out = np.full(n_joints, np.nan)
        out[: len(arr)] = arr
        return out
    return arr[:n_joints]


def read_topic_data(bag_path: str):
    """读取指定主题的 (时间, 7维 position) 序列，时间统一为相对 bag 开始的秒。
    对 left_arm_state 额外提取 velocity。"""
    bag_dir = Path(bag_path)
    mcap_file = find_mcap_file(bag_dir)
    topic_set = set(TOPICS)

    raw_pos = {t: [] for t in TOPICS}

    with open(mcap_file, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for schema, channel, message, ros_msg in reader.iter_decoded_messages():
            if channel.topic not in topic_set:
                continue
            try:
                pos = extract_field(ros_msg, "position", 7)
            except Exception:
                continue
            raw_pos[channel.topic].append((message.log_time, pos))

    all_ts = [ts for t in TOPICS for (ts, _) in raw_pos[t]]
    t0_ns = min(all_ts) if all_ts else 0

    data = {}
    for t in TOPICS:
        data[t] = {
            "time": [(ts - t0_ns) * 1e-9 for ts, _ in raw_pos[t]],
            "positions": [p for _, p in raw_pos[t]],
        }

    def _compute_velocity(topic_data):
        """用 position 数值差分计算速度: v = dp / dt，时间取中点。"""
        if len(topic_data["time"]) < 2:
            return {"time": np.array([]), "velocities": np.array([])}
        t_arr = np.array(topic_data["time"], dtype=float)
        p_arr = np.array(topic_data["positions"], dtype=float)
        dt = np.diff(t_arr)
        dp = np.diff(p_arr, axis=0)
        dt_safe = np.where(dt > 0, dt, np.nan)
        vel = dp / dt_safe[:, np.newaxis]
        t_mid = (t_arr[:-1] + t_arr[1:]) / 2.0
        return {"time": t_mid, "velocities": vel}

    data["left_state_velocity"] = _compute_velocity(data[LEFT_STATE_TOPIC])
    data["left_cmd_velocity"] = _compute_velocity(data[CMD_TOPIC])

    return data


# ---------------------------------------------------------------------------
# Gap detection & marking helpers
# ---------------------------------------------------------------------------

def _find_cmd_gaps(times, threshold_s=0.040):
    """返回 command 时间序列中间隔 > threshold_s 的 (start, end) 区间列表。"""
    if len(times) < 2:
        return []
    t_arr = np.asarray(times, dtype=float)
    dt = np.diff(t_arr)
    idx = np.where(dt > threshold_s)[0]
    return [(t_arr[i], t_arr[i + 1]) for i in idx]


def _mark_gaps_on_axes(axes, gaps, gap_threshold_ms):
    """在 axes（list of Axes）上用红色半透明区域标记 gap 时段。
    只在第一个子图的第一个 gap 上加 label，避免图例重复。"""
    for k, (t_start, t_end) in enumerate(gaps):
        for i, ax in enumerate(axes):
            lbl = (f"cmd gap >{gap_threshold_ms}ms"
                   if k == 0 and i == 0 else None)
            ax.axvspan(t_start, t_end,
                       color="red", alpha=0.15, zorder=0, label=lbl)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_and_save(data: dict, out_dir: Path, gap_threshold_ms: float = 40):
    """
    画图并保存：
    1) 每个 topic 单独一张图（7行子图）
    2) Left Arm State vs Command 合并到同一张图（7行子图，每行两条线）
    3) Left Arm 速度对比图

    在 command 相关的图上，标记 command 间隔 > gap_threshold_ms 的区域（红色半透明）。
    """
    from matplotlib.ticker import MaxNLocator, AutoMinorLocator, ScalarFormatter

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 检测 command gaps ----------
    cmd_times = data.get(CMD_TOPIC, {}).get("time", [])
    gaps = _find_cmd_gaps(cmd_times, threshold_s=gap_threshold_ms * 1e-3)

    if gaps:
        gap_dts = [end - start for start, end in gaps]
        print(f"  [gap] 检测到 {len(gaps)} 段 command 间隔 > {gap_threshold_ms}ms")
        print(f"         间隔范围: {min(gap_dts)*1e3:.1f}ms ~ {max(gap_dts)*1e3:.1f}ms, "
              f"总计 {sum(gap_dts):.3f}s")
    else:
        print(f"  [gap] 未发现 command 间隔 > {gap_threshold_ms}ms 的区段")

    def _beautify_time_axis(ax):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=10))
        ax.xaxis.set_minor_locator(AutoMinorLocator(n=4))
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_scientific(False)
        ax.xaxis.set_major_formatter(fmt)
        ax.grid(True, which="major", alpha=0.35, linewidth=0.8)
        ax.grid(True, which="minor", alpha=0.15, linewidth=0.6)

    # ===== 1) 每个 topic 单独画一张（增强刻度） =====
    for topic in TOPICS:
        t_arr = np.array(data[topic]["time"], dtype=float)
        pos_arr = np.array(data[topic]["positions"], dtype=float)

        if t_arr.size == 0:
            print(f"  [skip] {topic}: 无数据")
            continue

        fig, axes = plt.subplots(7, 1, figsize=(14, 10), sharex=True)
        fig.suptitle(TITLE_MAP.get(topic, topic), fontsize=14)

        for j in range(7):
            axes[j].plot(t_arr, pos_arr[:, j], linewidth=1.0)
            axes[j].set_ylabel(JOINT_NAMES[j], fontsize=9)
            _beautify_time_axis(axes[j])

        if topic == CMD_TOPIC and gaps:
            _mark_gaps_on_axes(list(axes), gaps, gap_threshold_ms)
            axes[0].legend(loc="upper right", fontsize=7, framealpha=0.9)

        axes[-1].set_xlabel("Time (s)", fontsize=10)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        safe_name = topic.replace("/", "_").strip("_")
        out_file = out_dir / f"joint_plot_{safe_name}.png"
        plt.savefig(out_file, dpi=180, bbox_inches="tight")
        plt.close()
        print(f"  已保存: {out_file}")

    # ===== 2) Left Arm State vs Command 合并到同一张图 =====
    left_state = data.get(LEFT_STATE_TOPIC, {"time": [], "positions": []})
    left_cmd = data.get(CMD_TOPIC, {"time": [], "positions": []})

    if (not left_state["time"]) or (not left_cmd["time"]):
        print("  [skip] Left Arm State vs Command: 数据不足")
        return

    ts = np.array(left_state["time"], dtype=float)
    ps = np.array(left_state["positions"], dtype=float)
    tc = np.array(left_cmd["time"], dtype=float)
    pc = np.array(left_cmd["positions"], dtype=float)

    fig2, axes2 = plt.subplots(7, 1, figsize=(14, 10), sharex=True)
    fig2.suptitle("Left Arm: State vs Command (Overlay)", fontsize=14)

    for j in range(7):
        axes2[j].plot(ts, ps[:, j], label="state", linewidth=1.2, alpha=0.85)
        axes2[j].plot(tc, pc[:, j], label="command", linewidth=1.2, alpha=0.85)
        axes2[j].set_ylabel(JOINT_NAMES[j], fontsize=9)
        _beautify_time_axis(axes2[j])

    if gaps:
        _mark_gaps_on_axes(list(axes2), gaps, gap_threshold_ms)

    for j in range(7):
        axes2[j].legend(loc="upper right", fontsize=7, framealpha=0.9)

    axes2[-1].set_xlabel("Time (s)", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    out_cmp = out_dir / "joint_plot_left_arm_state_vs_command.png"
    plt.savefig(out_cmp, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  已保存: {out_cmp}")

    # ===== 3) Left Arm 速度对比图（State vs Command，由 position 差分计算） =====
    sv = data.get("left_state_velocity", {"time": [], "velocities": []})
    cv = data.get("left_cmd_velocity", {"time": [], "velocities": []})
    has_sv = len(sv["time"]) > 0
    has_cv = len(cv["time"]) > 0

    if not has_sv and not has_cv:
        print("  [skip] Left Arm Velocity: 位置数据不足，无法计算速度")
    else:
        fig3, axes3 = plt.subplots(7, 1, figsize=(14, 10), sharex=True)
        fig3.suptitle("Left Arm — Velocity (dp/dt): State vs Command", fontsize=14)

        for j in range(7):
            if has_sv:
                axes3[j].plot(
                    sv["time"], sv["velocities"][:, j],
                    label="state vel", linewidth=1.0, alpha=0.85, color="tab:blue",
                )
            if has_cv:
                axes3[j].plot(
                    cv["time"], cv["velocities"][:, j],
                    label="command vel", linewidth=1.0, alpha=0.85, color="tab:orange",
                )
            axes3[j].set_ylabel(JOINT_NAMES[j], fontsize=9)
            _beautify_time_axis(axes3[j])

        if gaps:
            _mark_gaps_on_axes(list(axes3), gaps, gap_threshold_ms)

        for j in range(7):
            axes3[j].legend(loc="upper right", fontsize=7, framealpha=0.9)

        axes3[-1].set_xlabel("Time (s)", fontsize=10)
        plt.tight_layout(rect=[0, 0, 1, 0.96])

        out_vel = out_dir / "joint_plot_left_arm_velocity.png"
        plt.savefig(out_vel, dpi=180, bbox_inches="tight")
        plt.close()
        print(f"  已保存: {out_vel}")


def main():
    parser = argparse.ArgumentParser(description="绘制 rosbag 关节状态与命令时序图并保存为图片")
    parser.add_argument(
        "--bag",
        type=str,
        default=str(Path(__file__).resolve().parent / "output" / "bag_20260226_193600"),
        help="rosbag 目录路径（含 metadata.yaml 与 mcap 的目录）",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="图片输出目录，默认与 bag 同目录下的 joint_plots",
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=40,
        help="command 间隔阈值（毫秒），超过此值的间隔将被标红 (默认 40)",
    )
    args = parser.parse_args()

    bag_path = Path(args.bag)
    if not bag_path.is_dir():
        print(f"错误: bag 路径不存在或不是目录: {bag_path}")
        return 1
    if args.out:
        out_dir = Path(args.out)
    else:
        out_dir = bag_path / "joint_plots"

    data = read_topic_data(str(bag_path))
    print("绘图并保存...")
    plot_and_save(data, out_dir, gap_threshold_ms=args.gap_threshold)
    print("完成。")
    return 0


if __name__ == "__main__":
    exit(main())
