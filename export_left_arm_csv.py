#!/usr/bin/env python3
"""Export left arm action & state data from a Jazzy MCAP rosbag to CSV for analysis."""

import argparse
import csv
from pathlib import Path

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

JOINT_NAMES = [
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw",
    "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw",
]

ACTION_TOPIC = "/cr100/left_arm/online_joint_command"
STATE_TOPIC = "/cr100/left_arm_state"


def export_csv(bag_dir: str, output_dir: str):
    bag_path = Path(bag_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    mcap_files = sorted(bag_path.glob("*.mcap"))
    if not mcap_files:
        print(f"No .mcap files found in {bag_path}")
        return

    decoder = DecoderFactory()
    actions = []
    states = []

    for mcap_file in mcap_files:
        print(f"Reading {mcap_file.name} ...")
        with open(mcap_file, "rb") as f:
            reader = make_reader(f, decoder_factories=[decoder])
            for schema, channel, message, ros_msg in reader.iter_decoded_messages():
                if channel.topic == ACTION_TOPIC:
                    actions.append((message.log_time, ros_msg))
                elif channel.topic == STATE_TOPIC:
                    states.append((message.log_time, ros_msg))

    print(f"Action msgs: {len(actions)},  State msgs: {len(states)}")

    pos_cols = [f"pos_{j}" for j in JOINT_NAMES]
    vel_cols = [f"vel_{j}" for j in JOINT_NAMES]
    eff_cols = [f"eff_{j}" for j in JOINT_NAMES]

    # --- action CSV ---
    action_csv = out_path / "left_arm_action.csv"
    with open(action_csv, "w", newline="") as f:
        header = ["index", "log_time_ns", "log_time_sec", "stamp_sec", "stamp_ns", "frame_id"]
        header += pos_cols + vel_cols + eff_cols
        writer = csv.writer(f)
        writer.writerow(header)
        for i, (log_time, msg) in enumerate(actions):
            stamp_s = msg.header.stamp.sec
            stamp_ns = msg.header.stamp.nanosec
            row = [
                i, log_time, f"{log_time / 1e9:.9f}",
                stamp_s, stamp_ns, msg.header.frame_id,
            ]
            pos = list(msg.position) + [0.0] * (7 - len(msg.position))
            vel = list(msg.velocity) + [0.0] * (7 - len(msg.velocity))
            eff = list(msg.effort) + [0.0] * (7 - len(msg.effort))
            row += pos + vel + eff
            writer.writerow(row)
    print(f"Wrote {action_csv}  ({len(actions)} rows)")

    # --- state CSV ---
    state_csv = out_path / "left_arm_state.csv"
    with open(state_csv, "w", newline="") as f:
        header = ["index", "log_time_ns", "log_time_sec", "stamp_sec", "stamp_ns", "frame_id"]
        header += pos_cols + vel_cols + eff_cols
        writer = csv.writer(f)
        writer.writerow(header)
        for i, (log_time, msg) in enumerate(states):
            stamp_s = msg.header.stamp.sec
            stamp_ns = msg.header.stamp.nanosec
            row = [
                i, log_time, f"{log_time / 1e9:.9f}",
                stamp_s, stamp_ns, msg.header.frame_id,
            ]
            pos = list(msg.position) + [0.0] * (7 - len(msg.position))
            vel = list(msg.velocity) + [0.0] * (7 - len(msg.velocity))
            eff = list(msg.effort) + [0.0] * (7 - len(msg.effort))
            row += pos + vel + eff
            writer.writerow(row)
    print(f"Wrote {state_csv}  ({len(states)} rows)")

    # --- merged CSV: align action with nearest state by header stamp ---
    merged_csv = out_path / "left_arm_action_vs_state.csv"
    import numpy as np
    state_stamps_ns = np.array([
        s.header.stamp.sec * 10**9 + s.header.stamp.nanosec for _, s in states
    ])
    state_log_times = np.array([lt for lt, _ in states])

    with open(merged_csv, "w", newline="") as f:
        header = ["action_idx"]
        header += ["action_log_time_sec", "action_stamp_sec"]
        header += [f"action_{c}" for c in pos_cols]
        header += ["state_idx"]
        header += ["state_log_time_sec", "state_stamp_sec"]
        header += [f"state_{c}" for c in pos_cols]
        header += [f"diff_{c}" for c in pos_cols]
        header += ["stamp_delay_ms", "causal_delay_ms"]
        writer = csv.writer(f)
        writer.writerow(header)

        for i, (a_log, a_msg) in enumerate(actions):
            a_stamp_ns = a_msg.header.stamp.sec * 10**9 + a_msg.header.stamp.nanosec

            # nearest state by stamp
            nearest_idx = int(np.argmin(np.abs(state_stamps_ns - a_stamp_ns)))
            s_log_nearest, s_msg_nearest = states[nearest_idx]
            s_stamp_ns = s_msg_nearest.header.stamp.sec * 10**9 + s_msg_nearest.header.stamp.nanosec
            stamp_delay_ms = (s_stamp_ns - a_stamp_ns) / 1e6

            # causal: next state after action in log_time
            causal_idx = int(np.searchsorted(state_log_times, a_log))
            if causal_idx < len(states):
                causal_delay_ms = (state_log_times[causal_idx] - a_log) / 1e6
            else:
                causal_delay_ms = float("nan")

            a_pos = list(a_msg.position)
            s_pos = list(s_msg_nearest.position)
            diff = [round(s - a, 6) for s, a in zip(s_pos, a_pos)]

            row = [i]
            row += [f"{a_log / 1e9:.9f}", f"{a_stamp_ns / 1e9:.9f}"]
            row += a_pos
            row += [nearest_idx]
            row += [f"{s_log_nearest / 1e9:.9f}", f"{s_stamp_ns / 1e9:.9f}"]
            row += s_pos
            row += diff
            row += [f"{stamp_delay_ms:.3f}", f"{causal_delay_ms:.3f}"]
            writer.writerow(row)

    print(f"Wrote {merged_csv}  ({len(actions)} rows)")
    print(f"\nAll CSV files saved to: {out_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Export left arm action & state from Jazzy MCAP rosbag to CSV."
    )
    parser.add_argument(
        "bag_dir",
        nargs="?",
        default="/home/yjh/workspace/rosbag_lerobot_tool/output/new/bag_500",
        help="Path to bag directory containing .mcap file(s)",
    )
    parser.add_argument(
        "-o", "--output",
        default="/home/yjh/workspace/rosbag_lerobot_tool/output/csv",
        help="Output directory for CSV files",
    )
    args = parser.parse_args()
    export_csv(args.bag_dir, args.output)


if __name__ == "__main__":
    main()
