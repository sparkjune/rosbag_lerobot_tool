#!/usr/bin/env python3
"""Read and print all messages from a Jazzy-format MCAP rosbag (no ROS2 installation required)."""

import argparse
from pathlib import Path

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory


def print_bag_contents(bag_dir: str, max_msgs: int = 0, topic_filter: str = ""):
    bag_path = Path(bag_dir)
    mcap_files = sorted(bag_path.glob("*.mcap"))
    if not mcap_files:
        print(f"No .mcap files found in {bag_path}")
        return

    decoder = DecoderFactory()

    for mcap_file in mcap_files:
        print(f"\n{'='*80}")
        print(f"  MCAP File: {mcap_file.name}")
        print(f"{'='*80}")

        with open(mcap_file, "rb") as f:
            reader = make_reader(f, decoder_factories=[decoder])

            summary = reader.get_summary()
            if summary:
                print(f"\n--- Topics in this file ---")
                for _id, channel in summary.channels.items():
                    schema = summary.schemas.get(channel.schema_id)
                    type_name = schema.name if schema else "unknown"
                    print(f"  {channel.topic:55s}  [{type_name}]")
                print()

            count = 0
            for schema, channel, message, ros_msg in reader.iter_decoded_messages():
                if topic_filter and channel.topic != topic_filter:
                    continue

                topic = channel.topic
                ts_sec = message.log_time / 1e9

                print(f"\n--- [{count}] topic: {topic}  |  time: {ts_sec:.6f}s ---")

                if "CompressedImage" in schema.name:
                    print(f"  format: {ros_msg.format}")
                    print(f"  data size: {len(ros_msg.data)} bytes")
                    print(f"  header.stamp: {ros_msg.header.stamp.sec}.{ros_msg.header.stamp.nanosec:09d}")
                    print(f"  header.frame_id: {ros_msg.header.frame_id}")
                elif "JointState" in schema.name:
                    print(f"  header.stamp: {ros_msg.header.stamp.sec}.{ros_msg.header.stamp.nanosec:09d}")
                    print(f"  header.frame_id: {ros_msg.header.frame_id}")
                    print(f"  name:     {list(ros_msg.name)}")
                    print(f"  position: {list(ros_msg.position)}")
                    print(f"  velocity: {list(ros_msg.velocity)}")
                    print(f"  effort:   {list(ros_msg.effort)}")
                else:
                    print(f"  {ros_msg}")

                count += 1
                if max_msgs > 0 and count >= max_msgs:
                    print(f"\n... reached max_msgs limit ({max_msgs}), stopping.")
                    return

            print(f"\nTotal messages printed: {count}")


def main():
    parser = argparse.ArgumentParser(
        description="Read and print all messages from a Jazzy MCAP rosbag."
    )
    parser.add_argument(
        "bag_dir",
        nargs="?",
        default="/home/yjh/workspace/rosbag_lerobot_tool/output/new/bag_500",
        help="Path to bag directory containing .mcap file(s)",
    )
    parser.add_argument(
        "-n", "--max-msgs",
        type=int,
        default=0,
        help="Max number of messages to print (0 = all, default: 0)",
    )
    parser.add_argument(
        "-t", "--topic",
        type=str,
        default="",
        help="Only print messages from this topic (default: all topics)",
    )
    args = parser.parse_args()
    print_bag_contents(args.bag_dir, args.max_msgs, args.topic)


if __name__ == "__main__":
    main()
