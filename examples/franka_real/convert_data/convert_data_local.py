# -*- coding: utf-8 -*-

import argparse
import glob
import os
import pickle
import shutil
from collections import defaultdict
from pathlib import Path

from PIL import Image
import cv2
import numpy as np
from lerobot.common.datasets.lerobot_dataset import (HF_LEROBOT_HOME,
                                                     LeRobotDataset)
from scipy.spatial.transform import Rotation as R

"""
这个是放在那台linux电脑上面的转换的

注意: 由于openpi 用的lerobot的版本已经不存在了 只能通过clone到本地 然后切换到特定的commit 并利用本地安装的方式进行
可以使用 pip install -e . --no-deps 的方式 然后后面需要补充安装一些包

python /home/ubuntu/zzh/openpi/examples/franka_real/convert_data_local.py --save_demo --overwrite --convert_bgr_to_rgb

"""

OUTPUT_PATH =  Path("/home/ubuntu/robot_data/lerobot")

REPO_NAME = "test"

RAW_DATASET_NAMES= [
                    "bench_pick_red",
                    #"bench_pick_green",
                    #"bench_pick_blue",
                    #"bench_pick_yellow",
                    #"bench_two_blocks",
                    ]


TASK_DICT = {
    "test": "do something",

    "bench_pick_red": "Pick up the red block and put in the target place.",
    "bench_pick_green": "Pick up the green block and put in the target place.",
    "bench_pick_blue": "Pick up the blue block and put in the target place.",
    "bench_pick_yellow": "Pick up the yellow block and put in the target place.",

    "bench_two_blocks": "TODO",
}


RELATION_TO_TEXT = {
    "front":  "in front of",
    "behind": "behind",
    "left":   "to the left of",
    "right":  "to the right of",
    "on":     "on top of",
}

COLOR_TO_TEXT = {
    "blue":   "the blue block",
    "green":  "the green block",
    "red":    "the red block",
    "yellow": "the yellow block",
}

def parse_two_block_prompt(subtask_name: str) -> str:
    """
    Convert subtask name like 'blue_front_red' to natural language prompt.
    """
    parts = subtask_name.split("_")
    assert len(parts) == 3, f"Invalid subtask name: {subtask_name}"

    color1, relation, color2 = parts

    if relation not in RELATION_TO_TEXT:
        raise ValueError(f"Unknown relation: {relation}")

    obj1 = COLOR_TO_TEXT[color1]
    obj2 = COLOR_TO_TEXT[color2]
    rel  = RELATION_TO_TEXT[relation]

    prompt = f"Place {obj1} {rel} {obj2}."

    return prompt


DEMO_VISUALIZE_DIR = f"/home/ubuntu/zzh/openpi/examples/franka_real/convert_data_visualize/{REPO_NAME}"


def get_args():
    parser = argparse.ArgumentParser(description="generate lerobot data for real robot data")
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--data_dir", default="/data/robot_data")

    parser.add_argument("--skip_frames", default=2, type=int)
    parser.add_argument("--demo_num", default=2, type=int)

    parser.add_argument("--save_demo", action="store_true", default=False)
    parser.add_argument("--cal_euler_order", default="zyx", type=str) # 将四元数解算成欧拉角 （默认 ZYX，即 yaw-pitch-roll）
    parser.add_argument("--use_degrees", action="store_true", default=False) # 默认情况下欧拉角使用弧度进行计算
    parser.add_argument("--convert_bgr_to_rgb",action="store_true", default=False)

    return parser.parse_args()


def convert_color(image, mode="bgr2rgb"):
    if image is None:
        return None
    if mode == "bgr2rgb":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif mode == "rgb2bgr":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        raise ValueError("mode must be 'bgr2rgb' or 'rgb2bgr'!")


def save_image_pil(path, image_rgb):
    if image_rgb is None:
        return
    Image.fromarray(image_rgb).save(path, quality=95)


def main(data_dir, *, overwrite: bool=False, cal_euler_order: str = "zyx", use_degrees:bool =False, skip_frames : int = 0,
         convert_bgr_to_rgb : bool = False,):
    output_path = OUTPUT_PATH / REPO_NAME

    if output_path.exists():
        if overwrite:
            print(f"Overwriting existing dataset at {output_path}")
            shutil.rmtree(output_path)
        else:
            print(f"Dataset already exists at {output_path}, skipping creation. If you want to overwrite, set `overwrite=True`.")
            return

    dataset = LeRobotDataset.create(
        repo_id=REPO_NAME,
        robot_type="panda",
        fps=30,
        features={
            "image": {
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "second_image":{
                "dtype": "image",
                "shape": (480, 640, 3),
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["state"],
            },
            "actions": {
                "dtype": "float32",
                "shape": (8,),
                "names": ["actions"],
            },
        },
        image_writer_threads=10,
        image_writer_processes=5,
    )

    failed_files = []


    for task_name in RAW_DATASET_NAMES:
        demo_saved_num = 0
        task_dir = os.path.join(data_dir, task_name)

        if not os.path.isdir(task_dir):
            print(f"Skipping missing folder: {task_dir}")
            continue

        print(f"Processing task: {task_name}")
        print(f"Task directory: {task_dir}")

        # ===============================
        # 普通 task：一层目录
        # ===============================
        if task_name != "bench_two_blocks":
            task_prompt = TASK_DICT[task_name]

            pkl_paths = glob.glob(os.path.join(task_dir, "*", "*.pkl"))
            trajectories = defaultdict(list)

            for path in pkl_paths:
                traj_dir = os.path.dirname(path)
                traj_name = os.path.basename(traj_dir)
                trajectories[traj_name].append(path)

            for traj_name, frames in trajectories.items():
                print(f"traj: {traj_name} has {len(frames)} frames")
                step_num = 0
                this_traj_skip_frames = skip_frames
                for frame_path in sorted(frames):
                    ### 跳过前面的一些帧  收集数据的时候刚启动机械臂带来的误差
                    if this_traj_skip_frames > 0:
                        this_traj_skip_frames -= 1
                        print(f"[INFO] Skip Processing: {frame_path} ----- {this_traj_skip_frames}")
                        continue

                    try:
                        print(f"[INFO] Processing: {frame_path}")
                        with open(frame_path, "rb") as f:
                            episode = pickle.load(f)

                        cameras = episode["camera"]
                        serials = sorted(list(cameras.keys())) # 采集时候的相机序列号

                        ### 默认情况下相机保存的是 bgr 格式 (如果用cv2.imshow直接显示正确的颜色就可以判断为bgr)
                        if convert_bgr_to_rgb:
                            rgb1 = convert_color(cameras[serials[0]]["rgb"], "bgr2rgb")
                            rgb2 = convert_color(cameras[serials[1]]["rgb"], "bgr2rgb")
                            rgb3 = convert_color(cameras[serials[2]]["rgb"], "bgr2rgb")
                        else:
                            rgb1 = cameras[serials[0]]["rgb"]
                            rgb2 = cameras[serials[1]]["rgb"]
                            rgb3 = cameras[serials[2]]["rgb"]

                        ee_pos = np.array(episode["ee_pos"])  # (3,)
                        ee_quat = np.array(episode["ee_quat"])  # (4,)
                        control = np.array(episode["control"])  # (8,)  # control[:-1]  # 最后一个维度是夹爪的
                        joint_positions = np.array(episode["joint_positions"])  # (8,) # 最后一个维度是夹爪的
                        joint_velocities = np.array(episode["joint_velocities"])  # (8,)
                        gripper_position = np.array(episode["gripper_position"])  # (1,)
                        r = R.from_quat(ee_quat)
                        euler_angles = r.as_euler(cal_euler_order, degrees=use_degrees)  # 默认返回 [yaw, pitch, roll]，单位是弧度

                    ### 在采集数据的时候可能会因为某些原因导致文件出现问题
                    except Exception as e:
                        print(f"[ERROR] Failed to process {frame_path}: {e}")
                        failed_files.append(frame_path)
                        continue

                    #################################### 状态空间和动作空间的选择 ####################################

                    state = joint_positions[:]
                    actions = joint_positions.copy()
                    actions[-1] = control[-1]


                    if demo_saved_num < args.demo_num and args.save_demo:
                        demo_saved_num += 1
                        demo_dir = os.path.join(DEMO_VISUALIZE_DIR, f"{task_name}_{traj_name}")
                        os.makedirs(demo_dir, exist_ok=True)


                        if convert_bgr_to_rgb:
                            save_image_pil(os.path.join(demo_dir, f"rgb1_{step_num:04d}_image.png"), rgb1)
                            save_image_pil(os.path.join(demo_dir, f"rgb2_{step_num:04d}_wrist_image.png"), rgb2)
                            save_image_pil(os.path.join(demo_dir, f"rgb3_{step_num:04d}_second_image.png"), rgb3)
                        else:
                            cv2.imwrite(os.path.join(demo_dir, f"rgb1_{step_num:04d}_image.png"), rgb1)
                            cv2.imwrite(os.path.join(demo_dir, f"rgb2_{step_num:04d}_wrist_image.png"), rgb2)
                            cv2.imwrite(os.path.join(demo_dir, f"rgb3_{step_num:04d}_second_image.png"), rgb3)

                        stat_path = os.path.join(demo_dir, f"{step_num:04d}.txt")
                        with open(stat_path, "w") as f:
                            f.write("Camera Serials:\n")
                            for i, serial in enumerate(serials):
                                has_depth = "depth" in cameras[serial] and cameras[serial]["depth"] is not None
                                f.write(f"  Camera {i+1}: {serial}, Has Depth: {has_depth}\n")
                            f.write("\n")
                            f.write(f"Step: {step_num}\n")
                            f.write("ee_pos: " + np.array2string(ee_pos, separator=", ") + "\n\n")
                            f.write("ee_quat: " + np.array2string(ee_quat, separator=", ") + "\n\n")
                            f.write("euler_angles: " + np.array2string(euler_angles, separator=", ") + "\n\n")
                            f.write("control: " + np.array2string(control, separator=", ") + "\n\n")
                            f.write("joint_positions: " + np.array2string(joint_positions, separator=", ") + "\n\n")
                            f.write("joint_velocities: " + np.array2string(joint_velocities, separator=", ") + "\n\n")
                            f.write("gripper_position: " + np.array2string(gripper_position, separator=", ") + "\n\n")

                    step_num += 1
                    dataset.add_frame({
                            "image": rgb1,
                            "wrist_image": rgb2,
                            "second_image": rgb3,
                            "state": state.astype(np.float32),
                            "actions": actions.astype(np.float32),
                            "task": task_prompt,
                        })
                dataset.save_episode()

        # ===============================
        # bench_two_blocks：两层目录
        # ===============================
        else:
            # 遍历 subtask（blue_front_red 等）
            for subtask_name in sorted(os.listdir(task_dir)):
                subtask_dir = os.path.join(task_dir, subtask_name)
                if not os.path.isdir(subtask_dir):
                    continue

                # ⭐ 子任务级别 prompt（所有轨迹共用）
                task_prompt = parse_two_block_prompt(subtask_name)

                print(f"[Subtask] {subtask_name} -> {task_prompt}")

                pkl_paths = glob.glob(os.path.join(subtask_dir, "*", "*.pkl"))
                trajectories = defaultdict(list)

                for path in pkl_paths:
                    traj_dir = os.path.dirname(path)
                    traj_name = os.path.basename(traj_dir)
                    trajectories[traj_name].append(path)


                for traj_name, frames in trajectories.items():
                    print(f"traj: {traj_name} has {len(frames)} frames")
                    step_num = 0
                    this_traj_skip_frames = skip_frames
                    for frame_path in sorted(frames):

                        ### 跳过前面的一些帧  收集数据的时候刚启动机械臂带来的误差
                        if this_traj_skip_frames > 0:
                            this_traj_skip_frames -= 1
                            print(f"[INFO] Skip Processing: {frame_path} ----- {this_traj_skip_frames}")
                            continue

                        try:
                            print(f"[INFO] Processing: {frame_path}")
                            with open(frame_path, "rb") as f:
                                episode = pickle.load(f)

                            cameras = episode["camera"]
                            serials = sorted(list(cameras.keys())) # 采集时候的相机序列号

                            ### 默认情况下相机保存的是 bgr 格式 (如果用cv2.imshow直接显示正确的颜色就可以判断为bgr)
                            if convert_bgr_to_rgb:
                                rgb1 = convert_color(cameras[serials[0]]["rgb"], "bgr2rgb")
                                rgb2 = convert_color(cameras[serials[1]]["rgb"], "bgr2rgb")
                                rgb3 = convert_color(cameras[serials[2]]["rgb"], "bgr2rgb")
                            else:
                                rgb1 = cameras[serials[0]]["rgb"]
                                rgb2 = cameras[serials[1]]["rgb"]
                                rgb3 = cameras[serials[2]]["rgb"]

                            ee_pos = np.array(episode["ee_pos"])  # (3,)
                            ee_quat = np.array(episode["ee_quat"])  # (4,)
                            control = np.array(episode["control"])  # (8,)  # control[:-1]  # 最后一个维度是夹爪的
                            joint_positions = np.array(episode["joint_positions"])  # (8,) # 最后一个维度是夹爪的
                            joint_velocities = np.array(episode["joint_velocities"])  # (8,)
                            gripper_position = np.array(episode["gripper_position"])  # (1,)
                            r = R.from_quat(ee_quat)
                            euler_angles = r.as_euler(cal_euler_order, degrees=use_degrees)  # 默认返回 [yaw, pitch, roll]，单位是弧度

                        ### 在采集数据的时候可能会因为某些原因导致文件出现问题
                        except Exception as e:
                            print(f"[ERROR] Failed to process {frame_path}: {e}")
                            failed_files.append(frame_path)
                            continue

                        #################################### 状态空间和动作空间的选择 ####################################

                        state = joint_positions[:]
                        actions = joint_positions.copy()
                        actions[-1] = control[-1]


                        if demo_saved_num < args.demo_num and args.save_demo:
                            demo_saved_num += 1
                            demo_dir = os.path.join(DEMO_VISUALIZE_DIR, f"{task_name}_{traj_name}")
                            os.makedirs(demo_dir, exist_ok=True)


                            if convert_bgr_to_rgb:
                                save_image_pil(os.path.join(demo_dir, f"rgb1_{step_num:04d}_image.png"), rgb1)
                                save_image_pil(os.path.join(demo_dir, f"rgb2_{step_num:04d}_wrist_image.png"), rgb2)
                                save_image_pil(os.path.join(demo_dir, f"rgb3_{step_num:04d}_second_image.png"), rgb3)
                            else:
                                cv2.imwrite(os.path.join(demo_dir, f"rgb1_{step_num:04d}_image.png"), rgb1)
                                cv2.imwrite(os.path.join(demo_dir, f"rgb2_{step_num:04d}_wrist_image.png"), rgb2)
                                cv2.imwrite(os.path.join(demo_dir, f"rgb3_{step_num:04d}_second_image.png"), rgb3)

                            stat_path = os.path.join(demo_dir, f"{step_num:04d}.txt")
                            with open(stat_path, "w") as f:
                                f.write("Camera Serials:\n")
                                for i, serial in enumerate(serials):
                                    has_depth = "depth" in cameras[serial] and cameras[serial]["depth"] is not None
                                    f.write(f"  Camera {i+1}: {serial}, Has Depth: {has_depth}\n")
                                f.write("\n")
                                f.write(f"Step: {step_num}\n")
                                f.write("ee_pos: " + np.array2string(ee_pos, separator=", ") + "\n\n")
                                f.write("ee_quat: " + np.array2string(ee_quat, separator=", ") + "\n\n")
                                f.write("euler_angles: " + np.array2string(euler_angles, separator=", ") + "\n\n")
                                f.write("control: " + np.array2string(control, separator=", ") + "\n\n")
                                f.write("joint_positions: " + np.array2string(joint_positions, separator=", ") + "\n\n")
                                f.write("joint_velocities: " + np.array2string(joint_velocities, separator=", ") + "\n\n")
                                f.write("gripper_position: " + np.array2string(gripper_position, separator=", ") + "\n\n")

                        step_num += 1
                        dataset.add_frame({
                                "image": rgb1,
                                "wrist_image": rgb2,
                                "second_image": rgb3,
                                "state": state.astype(np.float32),
                                "actions": actions.astype(np.float32),
                                "task": task_prompt,
                            })
                    dataset.save_episode()

    print("\n===== Processing Summary =====")
    print(f"Failed: {len(failed_files)}")
    print(failed_files)



if __name__ == "__main__":
    args = get_args()
    main(args.data_dir, overwrite=args.overwrite, cal_euler_order=args.cal_euler_order,
         use_degrees=args.use_degrees, skip_frames=args.skip_frames,
         convert_bgr_to_rgb=args.convert_bgr_to_rgb,)