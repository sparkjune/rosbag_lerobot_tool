import rclpy
from rclpy.serialization import deserialize_message, serialize_message
from rosbag2_py import SequentialReader, SequentialWriter, StorageOptions, ConverterOptions, TopicMetadata
from rosidl_runtime_py.utilities import get_message
import sys
import os
import argparse
from pathlib import Path
from collections import deque
from statistics import median


STATE_HISTORY_MAXLEN = 50
STATE_HISTORY_HORIZON_NS = 1_000_000_000  # 1 秒时间窗，避免使用过旧的状态消息


def fix_timestamp(topic, raw_ts, last_ts_map):
    """修正单个 topic 的时间戳，保证同一 topic 内严格递增且无重复。"""
    if topic not in last_ts_map:
        last_ts_map[topic] = raw_ts
        return raw_ts

    prev_ts = last_ts_map[topic]
    if raw_ts <= prev_ts:
        new_ts = prev_ts + 1  # 1ns 步长，避免重复和倒退
    else:
        new_ts = raw_ts

    last_ts_map[topic] = new_ts
    return new_ts


def get_rosbag_options(path, serialization_format='cdr'):
    storage_options = StorageOptions(uri=path, storage_id='mcap')
    converter_options = ConverterOptions(
        input_serialization_format=serialization_format,
        output_serialization_format=serialization_format)
    return storage_options, converter_options


# def create_topic(writer, topic_name, topic_type, serialization_format='cdr'):
#     topic_metadata = TopicMetadata(
#         name=topic_name,
#         type=topic_type,
#         serialization_format=serialization_format)
#     writer.create_topic(topic_metadata)
def create_topic(writer, topic_id, t, serialization_format='cdr'):
    """Humble 兼容：TopicMetadata(name, type, serialization_format, offered_qos_profiles: str='')"""
    offered_qos = getattr(t, "offered_qos_profiles", "")
    if not isinstance(offered_qos, str):
        offered_qos = ""  # Jazzy 可能是 list/多行 YAML，Humble 只接受 str
    topic_metadata = TopicMetadata(
        t.name,
        t.type,
        serialization_format,
        offered_qos
    )
    writer.create_topic(topic_metadata)



def summarize_frame_stats(frames):
    stats = [frame.get("stats") for frame in frames if frame.get("stats")]
    if not stats:
        return

    deltas = [s["delta_ms"] for s in stats]
    avg_delta = sum(deltas) / len(deltas)
    max_delta = max(deltas)
    min_delta = min(deltas)
    max_pair = stats[deltas.index(max_delta)]["max_pair"]
    min_pair = stats[deltas.index(min_delta)]["max_pair"]

    print(
        f"\n对齐完成: 总帧数 = {len(frames)}, 平均时间戳差 = {avg_delta:.3f} ms, "
        f"最大时间戳差 = {max_delta:.3f} ms, 最小时间戳差 = {min_delta:.3f} ms"
    )
    print(f"最大时间戳差发生在: {max_pair[0]} 与 {max_pair[1]}")
    print(f"最小时间戳差发生在: {min_pair[0]} 与 {min_pair[1]}")


def align_bag(input_bag_path, output_bag_path, rebuild_timestamps=False):
    print(f"Processing bag: {input_bag_path} -> {output_bag_path}")

    reader = SequentialReader()
    storage_options, converter_options = get_rosbag_options(input_bag_path)
    reader.open(storage_options, converter_options)

    writer = SequentialWriter()
    out_storage_options = StorageOptions(uri=output_bag_path, storage_id='mcap')
    writer.open(out_storage_options, converter_options)

    topics_info = reader.get_all_topics_and_types()
    topic_type_map = {t.name: t.type for t in topics_info}

    # for idx,t in topics_info:
    #     create_topic(writer, idx, t.name, t.type)
    for idx, t in enumerate(topics_info, start=1):
        create_topic(writer, idx, t, serialization_format='cdr')


    image_topics = [
        '/camera/left/image_raw/compressed',
        '/camera/right/image_raw/compressed',
        '/camera_high/color/image_raw/compressed',
        # '/camera_low/color/image_raw/compressed'
    ]

    state_topics = [
        '/cr100/left_arm_state',
        '/cr100/right_arm_state',
        '/cr100/left_hand_state',
        '/cr100/right_hand_state'
    ]

    image_buffer = {}
    state_history = {topic: deque(maxlen=STATE_HISTORY_MAXLEN) for topic in state_topics}

    msg_classes = {}
    for name, type_name in topic_type_map.items():
        try:
            msg_classes[name] = get_message(type_name)
        except Exception as e:
            print(f"Warning: Could not load message type {type_name} for topic {name}: {e}")

    processed_count = 0
    frames = []

    while reader.has_next():
        topic, data, t = reader.read_next()

        if topic in state_topics:
            history = state_history[topic]
            history.append((data, t))
            newest_ts = history[-1][1]
            while len(history) > 1 and (newest_ts - history[0][1]) > STATE_HISTORY_HORIZON_NS:
                history.popleft()
            continue

        if topic in image_topics:
            if topic in image_buffer:
                # 说明上一帧未能集齐所有图像，旧数据作废
                pass

            image_buffer[topic] = (data, t)

            if len(image_buffer) == len(image_topics):
                if not all(state_history[tp] for tp in state_topics):
                    image_buffer = {}
                    continue

                image_ts_map = {tp: ts for tp, (_, ts) in image_buffer.items()}
                sync_timestamp = max(image_ts_map.values())  # 以最晚的图像时间戳作为对齐基准

                selected_states = {}
                per_topic_ts = dict(image_ts_map)
                for state_topic in state_topics:
                    candidates = state_history[state_topic]
                    best_entry = min(candidates, key=lambda item: abs(item[1] - sync_timestamp))
                    selected_states[state_topic] = (best_entry[0], best_entry[1])
                    per_topic_ts[state_topic] = best_entry[1]

                max_topic, max_ts = max(per_topic_ts.items(), key=lambda x: x[1])
                min_topic, min_ts = min(per_topic_ts.items(), key=lambda x: x[1])
                delta_ns = max_ts - min_ts
                delta_ms = delta_ns / 1e6
                print(
                    f"Frame #{processed_count + 1}: 时间跨度 {delta_ms:.3f} ms "
                    f"(最大差距: {max_topic} vs {min_topic})"
                )

                frame = {
                    "sync_ts": sync_timestamp,
                    "images": dict(image_buffer),
                    "states": selected_states,
                    "stats": {
                        "delta_ms": delta_ms,
                        "max_pair": (max_topic, min_topic),
                    },
                }
                frames.append(frame)

                image_buffer = {}
                processed_count += 1
                if processed_count % 10 == 0:
                    print(f"Aligned {processed_count} frames...", end='\r')

    if not frames:
        print("No complete frames found.")
        del writer
        del reader
        return

    frames_to_write = frames

    if not rebuild_timestamps:
        for frame in frames_to_write:
            for img_topic, (img_data, img_ts) in frame["images"].items():
                if img_topic in msg_classes:
                    msg = deserialize_message(img_data, msg_classes[img_topic])
                    if hasattr(msg, 'header'):
                        msg.header.stamp.sec = int(img_ts / 1e9)
                        msg.header.stamp.nanosec = int(img_ts % 1e9)
                        img_data = serialize_message(msg)
                writer.write(img_topic, img_data, img_ts)

            for state_topic, (st_data, st_ts) in frame["states"].items():
                if state_topic in msg_classes:
                    msg = deserialize_message(st_data, msg_classes[state_topic])
                    if hasattr(msg, 'header'):
                        msg.header.stamp.sec = int(st_ts / 1e9)
                        msg.header.stamp.nanosec = int(st_ts % 1e9)
                        st_data = serialize_message(msg)
                writer.write(state_topic, st_data, st_ts)

        print(f"\nFinished! Aligned {len(frames_to_write)} frames using original timestamps.")
        summarize_frame_stats(frames_to_write)
        del writer
        del reader
        return

    clean_frames = [frames[0]]
    for f in frames[1:]:
        if (f["sync_ts"] - clean_frames[-1]["sync_ts"]) < 5_000_000:
            continue
        clean_frames.append(f)

    frames_to_write = clean_frames

    if len(frames_to_write) == 1:
        single = frames_to_write[0]
        base_ts = single["sync_ts"]
        for img_topic, (img_data, _) in single["images"].items():
            if img_topic in msg_classes:
                msg = deserialize_message(img_data, msg_classes[img_topic])
                if hasattr(msg, 'header'):
                    msg.header.stamp.sec = int(base_ts / 1e9)
                    msg.header.stamp.nanosec = int(base_ts % 1e9)
                    img_data = serialize_message(msg)
            writer.write(img_topic, img_data, base_ts)
        for state_topic, (st_data, _) in single["states"].items():
            if state_topic in msg_classes:
                msg = deserialize_message(st_data, msg_classes[state_topic])
                if hasattr(msg, 'header'):
                    msg.header.stamp.sec = int(base_ts / 1e9)
                    msg.header.stamp.nanosec = int(base_ts % 1e9)
                    st_data = serialize_message(msg)
            writer.write(state_topic, st_data, base_ts)
        print("\nFinished! Aligned 1 frame (rebuilt timestamps).")
        summarize_frame_stats(frames_to_write)
        del writer
        del reader
        return

    first_ts = frames_to_write[0]["sync_ts"]
    last_ts = frames_to_write[-1]["sync_ts"]
    n = len(frames_to_write)

    total_span = max(last_ts - first_ts, 1)
    target_dt = total_span // (n - 1)

    min_dt = 10_000_000   # 10ms
    max_dt = 50_000_000   # 50ms
    target_dt = max(min_dt, min(max_dt, target_dt))

    for i, frame in enumerate(frames_to_write):
        new_ts = first_ts + i * target_dt

        for img_topic, (img_data, _) in frame["images"].items():
            if img_topic in msg_classes:
                msg = deserialize_message(img_data, msg_classes[img_topic])
                if hasattr(msg, 'header'):
                    msg.header.stamp.sec = int(new_ts / 1e9)
                    msg.header.stamp.nanosec = int(new_ts % 1e9)
                    img_data = serialize_message(msg)
            writer.write(img_topic, img_data, new_ts)

        for state_topic, (st_data, _) in frame["states"].items():
            if state_topic in msg_classes:
                msg = deserialize_message(st_data, msg_classes[state_topic])
                if hasattr(msg, 'header'):
                    msg.header.stamp.sec = int(new_ts / 1e9)
                    msg.header.stamp.nanosec = int(new_ts % 1e9)
                    st_data = serialize_message(msg)
            writer.write(state_topic, st_data, new_ts)

    print(f"\nFinished! Aligned {len(frames_to_write)} frames (rebuilt timestamps).")
    summarize_frame_stats(frames_to_write)
    del writer
    del reader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align ROS2 bag to images.")
    parser.add_argument("--input_bag", help="Path to input bag")
    parser.add_argument("--rebuild_ts", choices=["true", "false"], default="false",
                        help="是否重建帧时间戳；true=重建，false=使用原始时间戳，默认false")
    parser.add_argument("--output", help="Path to output bag (optional)")

    args = parser.parse_args()

    input_path = args.input_bag
    if args.output:
        output_path = args.output
    else:
        p = Path(input_path)
        output_path = str(p.parent / (p.stem + "_aligned"))

    if os.path.exists(output_path):
        import shutil
        print(f"Removing existing output: {output_path}")
        shutil.rmtree(output_path)

    rebuild_flag = (args.rebuild_ts.lower() == "true")
    align_bag(input_path, output_path, rebuild_timestamps=rebuild_flag)
