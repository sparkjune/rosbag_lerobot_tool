0， ros2版本不同导致无法解析，用于当rosbagrecord 的ros2版本是jazzy（ubuntu2404） 然后处理的环境是humble（ubuntu2204）这个版本的
    python fix_metadata_batch.py --dir=/home/yjh/temp/all/office_left_by_motionplanning/dataset_20260205
    
1,  对齐时间辍（对应的topic要适当的修改）（不同的人conda环境可能不同）
    conda activate lerobotv2（不同的人conda环境可能不同）
    # remember , if topic change , have update code.  now we add command topic for action ,but command  topc not in time_align_topic list (it seems like just for image and state have difference, 
    because no command  not any negitave effect)
    python ./rosbag_tool/align_bag_files.py --input_bag=/home/yjh/workspace/dataset_space/origin/bag_20260114_145903 --rebuild_ts=true --output=/home/yjh/workspace/dataset_space/time_align/hospital/ 

2, 转换数据（对应的topic要适当的修改）（不同的人conda环境可能不同）
    conda activate rosenv312（不同的人conda环境可能不同）
    # make sure that command topic name is same with you joint_state name, and sequence, else it will be action 0
    # python rosbag2lerobot_v2.py
    优化转换速度版本
    python rosbag2lerobotv2_new.py     --bags_dir /home/yjh/temp/all/office_left_by_motionplanning_time_align/     --output_dir /home/yjh/temp/all/lerobot_v21/office_left_by_motionplanning     --repo_id cr100_open_door_by_motionplanning     --task "cr100 open door" --cameras cam_high cam_left_wrist cam_right_wrist

3, 合并数据 （不同的人conda环境可能不同）
    # lerobot v2.1 don`t have tool to merge data, so we have to upgrade to v3.0  and merge , and downgrade.
    detail see https://github.com/Tavish9/any4lerobot/tree/main this ,for toole