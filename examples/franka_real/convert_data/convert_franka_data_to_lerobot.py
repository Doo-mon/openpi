# -*- coding: utf-8 -*-

import argparse
import glob
import os
import pickle
import shutil
from collections import defaultdict

from PIL import Image
import cv2
import numpy as np
from lerobot.common.datasets.lerobot_dataset import (HF_LEROBOT_HOME,
                                                     LeRobotDataset)
from scipy.spatial.transform import Rotation as R

"""
处理三个视角的数据 --convert_bgr_to_rgb 将原始收集的数据转换成rgb

python /home/jusheng/openpi/examples/franka_real/convert_data/convert_franka_data_to_lerobot.py --save_demo --overwrite --convert_bgr_to_rgb

"""


# REPO_NAME = "test"          #    chips_ee  chips_joint  pai2_joint
# RAW_DATASET_NAMES = ["test"]       # "biscuit"    "bread"    oreo2    "chips"  "pai", "pai2"


# REPO_NAME = "pickup_blocks"

# # RAW_DATASET_NAMES = ["redbox", "greenbox", "yellowbox", "bluebox"] # , "orangebox"]
# # RAW_DATASET_NAMES = ["yellowbox", "bluebox"] # , "orangebox"]
# RAW_DATASET_NAMES = ["orangebox_stack"]


# TASK_DICT = {
#     "test": "do something",
#     "oreo2": "Pick up Oreo from the shelf and put it in the basket.",
#     "chips": "Pick up the potato chip can on the refrigerator shelf and put it into the basket on the right.",
#     "pai": "Pick up the red Pai on the table.",
#     "pai2": "Pick up the red Pai on the table.",
#     "redbox": "Pick up the red block on the table.",
#     "greenbox": "Pick up the green block on the table.",
#     "yellowbox": "Pick up the yellow block on the table.",
#     "bluebox": "Pick up the blue block on the table.",
#     "orangebox": "Pick up the orange block on the table.",
#     "orangebox_stack": "Pick up the orange block and stack on the other orange block"
# }



REPO_NAME = "bench_pick_place_red"

RAW_DATASET_NAMES= [
                    # "bench_pick_red",
                    # "bench_pick_red_green",
                    "bench_pick_place_red",

                    # "pull_drawer",

                    # "close_door",
                    # "pick_block",
                    # "stack_block",
                    # "press_button",

                    # "pick_object_and_put_in_twice",
                    # "open_drawer_and_put_in_object",
                    # "put_in_object_and_close_door",
                    ]




TASK_DICT = {
    "test": "do something",

    "bench_pick_place_red":"Pick up the red block and put in the target place.",

    "bench_pick_red": "Pick up the red block and put in the target place.",
    "bench_pick_red_green": "Pick up the red block and put it on the green block.",

    "pick_block": "Pick up the red block on the table.",
    "stack_block":"Pick up the red block and stack on the green block.",
    "close_door": "Close the microwave oven door.",
    "press_button": "Press the green button.",
    "pull_drawer": "Pull out the top drawer",

    "pick_object_and_put_in_twice":"Pick up the red and orange cubes in turn and place them in the green dish.",
    "open_drawer_and_put_in_object":"Open the top drawer and pick up the red cube and put it in.",
    "put_in_object_and_close_door":"Pick up the red plate, put it in the microwave, and close the door.",
}




DEMO_VISUALIZE_DIR = f"/home/jusheng/openpi/temp_visualize/{REPO_NAME}"

def get_args():
    parser = argparse.ArgumentParser(description="generate lerobot data for real robot data")
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--data_dir", default="/home/jusheng/openpi/datasets/real_robot")

    parser.add_argument("--skip_frames", default=5, type=int)
    parser.add_argument("--save_demo", action="store_true", default=False)
    parser.add_argument("--demo_num", default=2, type=int)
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


def main(data_dir, *,
         overwrite: bool=False,
         push_to_hub: bool=False,
         cal_euler_order: str = "zyx",
         use_degrees:bool =False,
         skip_frames : int = 0,
         convert_bgr_to_rgb : bool = False,
         ):
    output_path = HF_LEROBOT_HOME / REPO_NAME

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
            # "joint_positions": {
            #     "dtype": "float32",
            #     "shape": (8,),
            #     "names": ["joint_positions"],
            # },
            # "joint_velocities": {
            #     "dtype": "float32",
            #     "shape": (8,),
            #     "names": ["joint_velocities"],
            # },
            # "gripper_position": {
            #     "dtype": "float32",
            #     "shape": (1,),
            #     "names": ["gripper_position"],
            # }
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

        pkl_paths = glob.glob(os.path.join(task_dir, "*", "*.pkl"))
        trajectories = defaultdict(list)
        for path in pkl_paths:
            traj_dir = os.path.dirname(path)          # 获取轨迹目录路径
            traj_name = os.path.basename(traj_dir)    # 获取轨迹名（例如 0725_165547）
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

                    # depth1 = cameras[serials[0]].get("depth", None)
                    # depth2 = cameras[serials[1]].get("depth", None)
                    # depth3 = cameras[serials[2]].get("depth", None)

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


                # state = joint_positions[:]
                # actions = control[:]

                # TODO:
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
                        "task": TASK_DICT[task_name],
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