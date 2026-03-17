import rclpy
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions
from collections import defaultdict
import argparse

def calculate_topic_statistics(bag_path, topics):
    storage_options = StorageOptions(uri=bag_path, storage_id='mcap')
    converter_options = ConverterOptions('', '')

    reader = SequentialReader()
    reader.open(storage_options, converter_options)

    topic_data = {topic: [] for topic in topics}

    while reader.has_next():
        topic, _, timestamp = reader.read_next()
        if topic in topic_data:
            topic_data[topic].append(timestamp)

    for topic, timestamps in topic_data.items():
        if len(timestamps) < 2:
            print(f"Topic: {topic} has insufficient data for statistics.")
            continue

        deltas = [timestamps[i] - timestamps[i - 1] for i in range(1, len(timestamps))]
        max_delta = max(deltas)
        min_delta = min(deltas)
        max_delta_frame = (deltas.index(max_delta) + 1, deltas.index(max_delta) + 2)
        min_delta_frame = (deltas.index(min_delta) + 1, deltas.index(min_delta) + 2)
        frequency = len(timestamps) / ((timestamps[-1] - timestamps[0]) * 1e-9)

        print(f"Topic: {topic}")
        print(f"  Frequency: {frequency:.2f} Hz")
        print(f"  Max Delta: {max_delta * 1e-6:.3f} ms (Between Frame {max_delta_frame[0]} and Frame {max_delta_frame[1]})")
        print(f"  Min Delta: {min_delta * 1e-6:.3f} ms (Between Frame {min_delta_frame[0]} and Frame {min_delta_frame[1]})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate topic statistics from a ROS2 bag.")
    parser.add_argument("--bag_path", help="Path to the ROS2 bag directory")
    args = parser.parse_args()

    bag_path = args.bag_path
    topics = [
        '/camera/left/image_raw',
        '/camera/right/image_raw',
        '/camera_high/color/image_raw',
        '/camera_low/color/image_raw',
        '/cr100/left_arm_state',
        '/cr100/right_arm_state',
        '/cr100/left_hand_state',
        '/cr100/right_hand_state'
    ]

    calculate_topic_statistics(bag_path, topics)