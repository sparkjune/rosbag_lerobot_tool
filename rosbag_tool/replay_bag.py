#!/usr/bin/env python3
import cv2
import numpy as np
import matplotlib
import bisect
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from cv_bridge import CvBridge
import rclpy
from rclpy.serialization import deserialize_message
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, Info
from rosidl_runtime_py.utilities import get_message
import argparse
import sys

class AdvancedVisualizer:
    def __init__(self, bag_path):
        # ROS2 bag接口初始化[7](@ref)
        self.storage_options = StorageOptions(
            uri=bag_path,
            storage_id='mcap'
        )
        self.converter_options = ConverterOptions('', '')
        
        # 定义感兴趣的话题
        self.topics = {
            'images': [
                '/camera/left/image_raw/compressed',
                '/camera/right/image_raw/compressed',
                '/camera_high/color/image_raw/compressed',
                '/camera_low/color/image_raw/compressed'
            ],
            'arms': [
                '/cr100/left_arm_state',
                '/cr100/right_arm_state'
            ],
            'hands': [
                '/cr100/left_hand_state',
                '/cr100/right_hand_state'
            ]
        }

        # 获取元数据[6](@ref)
        self._read_metadata(bag_path)
        self._init_reader()
        
        self.bridge = CvBridge()
        self._init_visualization()
        self._preallocate_memory()

    def _read_metadata(self, bag_path):
        """读取bag元数据并计算消息总数[6](@ref)"""
        info = Info()
        metadata = info.read_metadata(bag_path, "mcap")
        self.start_time_ns = metadata.starting_time.nanoseconds
        self.duration_ns = metadata.duration.nanoseconds
        self.msg_count = sum(topic.message_count for topic in metadata.topics_with_message_count)
        print(f"bag文件元数据: {self.msg_count}条消息, 时长: {self.duration_ns/1e9:.2f}s")

    def _init_reader(self):
        """初始化读取器并获取话题类型[7](@ref)"""
        self.reader = SequentialReader()
        self.reader.open(self.storage_options, self.converter_options)
        self.topic_types = {
            t.name: t.type 
            for t in self.reader.get_all_topics_and_types()
        }

    def _init_visualization(self):
        """可视化布局优化（四行式结构：Arm1, Hand1, Arm2, Hand2）"""
        self.fig = plt.figure(figsize=(40, 22))
        # 增加行数以容纳更多图表
        gs = GridSpec(20, 12, figure=self.fig,
                    width_ratios=[1]*12,
                    hspace=0.6, wspace=0.3)
        
        # 四路图像显示区域（右侧4个宽列）
        self.img_axes = [
            self.fig.add_subplot(gs[0:5, 8:12]),   # Top
            self.fig.add_subplot(gs[5:10, 8:12]),  # Middle 1
            self.fig.add_subplot(gs[10:15, 8:12]), # Middle 2
            self.fig.add_subplot(gs[15:20, 8:12])  # Bottom
        ]
        for ax in self.img_axes:
            ax.axis('off')
        self.img_displays = [ax.imshow(np.zeros((480,640,3))) for ax in self.img_axes]

        # 关节曲线区域
        self.arm_axes = []
        self.hand_axes = []

        # Arm1 (7 joints)
        self.arm_axes.append([self.fig.add_subplot(gs[0:4, col]) for col in range(7)])
        # Hand1 (6 joints)
        self.hand_axes.append([self.fig.add_subplot(gs[5:9, col]) for col in range(6)])
        # Arm2 (7 joints)
        self.arm_axes.append([self.fig.add_subplot(gs[10:14, col]) for col in range(7)])
        # Hand2 (6 joints)
        self.hand_axes.append([self.fig.add_subplot(gs[15:19, col]) for col in range(6)])
        
        self._init_joint_plots()

    def _init_joint_plots(self):
        """关节曲线初始化"""
        self.arm_lines = [[], []]
        self.hand_lines = [[], []]

        # Arms
        for arm_idx in range(2):
            for joint_idx in range(7):
                ax = self.arm_axes[arm_idx][joint_idx]
                line, = ax.plot([], [], 'b-', lw=1.5)
                self.arm_lines[arm_idx].append(line)
                
                ax.set_title(f'Arm{arm_idx+1} J{joint_idx+1}', fontsize=9)
                ax.set_ylim(-3.5, 3.5)
                ax.yaxis.set_major_locator(MultipleLocator(1))

        # Hands
        for hand_idx in range(2):
            for joint_idx in range(6):
                ax = self.hand_axes[hand_idx][joint_idx]
                line, = ax.plot([], [], 'g-', lw=1.5) # Use green for hands
                self.hand_lines[hand_idx].append(line)

                ax.set_title(f'Hand{hand_idx+1} J{joint_idx+1}', fontsize=9)
                ax.set_ylim(0, 1200) 
                ax.yaxis.set_major_locator(MultipleLocator(200))

    def _preallocate_memory(self):
        """内存预分配优化（基于元数据）[6](@ref)"""
        # 使用列表存储异步数据
        self.data_buffers = {
            topic: {'time': [], 'data': []} 
            for topic in self.topics['images'] + self.topics['arms'] + self.topics['hands']
        }

    def process_messages(self):
        """消息处理主循环（带异常处理）[7](@ref)"""
        topic_types = {t.name: t.type for t in self.reader.get_all_topics_and_types()}
        
        print("开始处理消息...")
        processed_count = 0
        total_read = 0
        
        while self.reader.has_next() and rclpy.ok():
            topic, data, timestamp = self.reader.read_next()
            total_read += 1
            
            if topic in self.data_buffers:
                msg = self._deserialize_message(topic, data, topic_types)
                rel_time = (timestamp - self.start_time_ns) * 1e-9
                
                if topic in self.topics['images']:
                    self._process_image_msg(topic, msg, rel_time)
                else:
                    self._process_joint_msg(topic, msg, rel_time)
                
                processed_count += 1
                if processed_count % 100 == 0:
                    print(f"已处理 {processed_count} 条有效消息 (总读取: {total_read})")
        
        print(f"处理完成! 总共读取: {total_read}, 有效消息: {processed_count}")
        
        # 计算并打印每个话题的统计信息
        print("\n话题统计:")
        min_fps = float('inf')
        
        for topic, buffer in self.data_buffers.items():
            count = len(buffer['time'])
            if count > 1:
                start_t = buffer['time'][0]
                end_t = buffer['time'][-1]
                duration = end_t - start_t
                fps = count / duration if duration > 0 else 0
                print(f"  - {topic}: {count} 帧, FPS: {fps:.2f}")
                print(f"    时间范围: {start_t:.3f}s -> {end_t:.3f}s (时长: {duration:.2f}s)")
                
                if fps > 0 and fps < min_fps:
                    min_fps = fps
            else:
                print(f"  - {topic}: {count} 帧 (数据不足计算FPS)")

        # 如果没有有效FPS，默认20Hz
        if min_fps == float('inf'):
            min_fps = 20.0
            print(f"无法计算最小FPS，使用默认值: {min_fps}")
        else:
            print(f"\n检测到最低FPS: {min_fps:.2f}")

        self._create_animation(min_fps)

    def _deserialize_message(self, topic, data, topic_types):
        """消息反序列化"""
        msg_type = get_message(topic_types[topic])
        return deserialize_message(data, msg_type)

    def _process_image_msg(self, topic, msg, rel_time):
        """单帧图像处理"""
        try:
            # cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            cv_img = self.bridge.compressed_imgmsg_to_cv2(msg)
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            self.data_buffers[topic]['time'].append(rel_time)
            self.data_buffers[topic]['data'].append(rgb_img)
        except Exception as e: 
            print(f"图像解码失败 ({topic}): {str(e)}")

    def _process_joint_msg(self, topic, msg, rel_time):
        """单帧关节数据处理"""
        if hasattr(msg, 'position') and len(msg.position) > 0:
            self.data_buffers[topic]['time'].append(rel_time)
            self.data_buffers[topic]['data'].append(msg.position)

    def _create_animation(self, fps):
        """动画创建（基于最低FPS）"""
        interval_ms = int(1000 / fps)
        total_frames = int(self.duration_ns / 1e9 * fps) + 1
        
        print(f"创建动画: {total_frames} 帧, 间隔: {interval_ms}ms ({fps:.2f} FPS)")
        
        # 保存FPS供update使用
        self.fps = fps
        
        ani = FuncAnimation(
            self.fig, self._update,
            frames=total_frames,
            init_func=self._init_plots,
            interval=interval_ms,
            blit=True,
            cache_frame_data=False
        )
        plt.show()

    def _init_plots(self):
        """图形元素初始化（动态布局）"""
        duration = self.duration_ns / 1e9
        
        # 初始化图像为全黑（确保循环播放时重置状态）
        for i, topic in enumerate(self.topics['images']):
            self.img_displays[i].set_data(np.zeros((480,640,3)))
        
        # Arms
        for arm_idx in range(2):
            for joint_idx in range(7):
                ax = self.arm_axes[arm_idx][joint_idx]
                ax.grid(True, which='both', linestyle='--')
                ax.set_xlim(0, duration)
                if joint_idx == 0: ax.set_ylabel('Radians')

        # Hands
        for hand_idx in range(2):
            for joint_idx in range(6):
                ax = self.hand_axes[hand_idx][joint_idx]
                ax.grid(True, which='both', linestyle='--')
                ax.set_xlim(0, duration)
                if joint_idx == 0: ax.set_ylabel('Value')

        all_lines = [line for arm in self.arm_lines for line in arm] + \
                    [line for hand in self.hand_lines for line in hand]
        return self.img_displays + all_lines

    def _update(self, frame):
        """动画更新（性能优化）"""
        current_time = frame / self.fps
        current_time_ms = current_time * 1000.0
        log_lines = []  # 收集当前帧所有话题的时间戳日志
        
        # 图像帧更新
        for i, topic in enumerate(self.topics['images']):
            buffer = self.data_buffers[topic]
            if not buffer['time']: continue
            
            # 查找最近的帧
            idx = bisect.bisect_right(buffer['time'], current_time) - 1
            if idx >= 0:
                self.img_displays[i].set_data(buffer['data'][idx])
                # 收集图像帧时间戳日志
                timestamp_ms = buffer['time'][idx] * 1000.0
                log_lines.append(f"[IMAGE] topic={topic}, t={timestamp_ms:.2f} ms")
        
        # 关节曲线更新
        # 更新Arm (J1-J7)
        for i, topic in enumerate(self.topics['arms']):
            buffer = self.data_buffers[topic]
            if not buffer['time']: continue
            
            idx = bisect.bisect_right(buffer['time'], current_time)
            if idx > 0:
                times = buffer['time'][:idx]
                positions = buffer['data'][:idx]
                try:
                    pos_array = np.array(positions)
                    if pos_array.ndim == 2:
                        # 只更新前7个关节
                        for j in range(min(7, pos_array.shape[1])):
                            self.arm_lines[i][j].set_data(times, pos_array[:, j])
                            
                            ax = self.arm_lines[i][j].axes
                            if times[-1] > ax.get_xlim()[1]:
                                ax.set_xlim(0, times[-1] * 1.1)
                        # 收集手臂话题时间戳日志
                        timestamp_ms = times[-1] * 1000.0
                        log_lines.append(f"[ARM ] topic={topic}, t={timestamp_ms:.2f} ms")
                except Exception:
                    pass

        # 更新Hand (6个关节)
        for i, topic in enumerate(self.topics['hands']):
            buffer = self.data_buffers[topic]
            if not buffer['time']: continue
            
            idx = bisect.bisect_right(buffer['time'], current_time)
            if idx > 0:
                times = buffer['time'][:idx]
                positions = buffer['data'][:idx]
                try:
                    pos_array = np.array(positions)
                    if pos_array.ndim == 2:
                        for j in range(min(6, pos_array.shape[1])):
                            self.hand_lines[i][j].set_data(times, pos_array[:, j])
                            
                            ax = self.hand_lines[i][j].axes
                            if times[-1] > ax.get_xlim()[1]:
                                ax.set_xlim(0, times[-1] * 1.1)
                        # 收集手部话题时间戳日志
                        timestamp_ms = times[-1] * 1000.0
                        log_lines.append(f"[HAND] topic={topic}, t={timestamp_ms:.2f} ms")
                except Exception:
                    pass
        
        # 输出所有话题的时间戳日志
        for line in log_lines:
            print(line)
        
        # 计算并输出同一帧中话题间的最大时间戳差距
        if log_lines:
            timestamps = [float(line.split('t=')[1].split(' ')[0]) for line in log_lines if 't=' in line]
            if len(timestamps) > 1:
                max_diff = max(timestamps) - min(timestamps)
                print(f"[FRAME] 最大时间戳差距: {max_diff:.2f} ms")
                print()  # 添加空行作为间隔

        all_lines = [line for arm in self.arm_lines for line in arm] + \
                    [line for hand in self.hand_lines for line in hand]
        return self.img_displays + all_lines

def main():
    rclpy.init()
    try:
        parser = argparse.ArgumentParser(
            description='Replay a ROS2 bag (mcap) and visualize images/joints')
        # 支持通过 --bag_file / -b 提供路径
        parser.add_argument('--bag_file', '-b', dest='bag_file',
                            help='Path to bag directory or mcap prefix',
                            metavar='PATH', required=True)

        args = parser.parse_args()

        # 直接使用 --bag_file 的值
        bag_file = args.bag_file

        if not bag_file:
            parser.print_help()
            print("\n错误: 请输入 bag_file 路径。例如：python3 replay_bag.py --bag_file /home/x100/wh/rosbag_algin/bag/my_bag2_align")
            sys.exit(1)
        visualizer = AdvancedVisualizer(bag_file)
        visualizer.process_messages()
    except KeyboardInterrupt:
        print("\n用户中断，正在退出...")
    except Exception as e:
        print(f"运行时异常: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print("正在清理资源...")
        try:
            plt.close('all')
        except:
            pass
            
        if rclpy.ok():
            rclpy.shutdown()
        print("已退出")

if __name__ == '__main__':
    main()