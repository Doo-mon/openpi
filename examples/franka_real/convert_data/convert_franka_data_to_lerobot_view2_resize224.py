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
处理两个视角的数据 并将其大小修改成224 --convert_bgr_to_rgb 将原始收集的数据转换成rgb

python /home/jusheng/openpi/examples/franka_real/convert_data/convert_franka_data_to_lerobot_view2_resize224.py --save_demo --overwrite --convert_bgr_to_rgb

"""
#### TODO: 这个版本尝试一下 state 和 action 同步


# "franka_long"
# "franka_long_pick_twice"
# "franka_long_put_close"
# "franka_long_open_put"


# "franka_short"
# "franka_short_wo_pull_drawer"
# "franka_short_pick_block"
# "franka_short_close_door"
# "franka_short_pull_drawer"
# "franka_short_stack_block"
# "franka_short_press_button"

REPO_NAME = "franka_long_resize"

RAW_DATASET_NAMES= [
                    # "pull_drawer",

                    # "close_door",
                    # "pick_block",
                    # "stack_block",
                    # "press_button",

                    "pick_object_and_put_in_twice",
                    "open_drawer_and_put_in_object",
                    "put_in_object_and_close_door",
                    ]

TASK_DICT = {
    "test": "do something",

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

    parser.add_argument("--skip_frames", default=30, type=int)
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

def resize_with_pad(images: np.ndarray, height: int, width: int, method=Image.BILINEAR) -> np.ndarray:
    if images.shape[-3:-1] == (height, width):
        return images

    original_shape = images.shape

    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(im), height, width, method=method) for im in images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image  # No need to resize if the image is already the correct size.

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)

    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    assert zero_image.size == (width, height)
    return zero_image


def save_image_pil(path, image_rgb):
    if image_rgb is None:
        return
    Image.fromarray(image_rgb).save(path, quality=95)



def main(data_dir, *,
         overwrite : bool=False,
         push_to_hub : bool=False,
         cal_euler_order : str = "zyx",
         use_degrees : bool =False,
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
                "shape": (224, 224, 3),
                "names": ["height", "width", "channel"],
            },
            "wrist_image": {
                "dtype": "image",
                "shape": (224, 224, 3),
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

    failed_files = []  # 记录读取失败的文件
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

                if this_traj_skip_frames > 0:
                    this_traj_skip_frames -= 1
                    print(f"[INFO] Skip Processing: {frame_path} ----- {this_traj_skip_frames}")
                    continue

                try:
                    print(f"[INFO] Processing: {frame_path}")
                    with open(frame_path, "rb") as f:
                        episode = pickle.load(f)

                    if "camera" in episode:
                        # 新数据格式
                        cameras = episode["camera"]
                        serials = sorted(list(cameras.keys()))  # 相机序列号排序
                        rgb1 = cameras[serials[0]]["rgb"]
                        rgb2 = cameras[serials[1]]["rgb"]
                    elif "rgb1" in episode and "rgb2" in episode:
                        # 旧数据格式
                        print("[Warning] This is old data, it will use default order to generate data!")
                        rgb1 = episode["rgb1"]
                        rgb2 = episode["rgb2"]
                    else:
                        raise ValueError("Episode format errors")

                    if convert_bgr_to_rgb:
                        print("[INFO] Convert bgr image to rgb.")
                        rgb1 = convert_color(rgb1, "bgr2rgb")
                        rgb2 = convert_color(rgb2, "bgr2rgb")

                    print("[INFO] Resize images to 224.")
                    rgb1 = resize_with_pad(rgb1, 224, 224)
                    rgb2 = resize_with_pad(rgb2, 224, 224)

                    #print(rgb1.shape, rgb1.dtype, rgb1.min(), rgb1.max(), type(rgb1))


                    ee_pos = np.array(episode["ee_pos"])  # (3,)
                    ee_quat = np.array(episode["ee_quat"])  # (4,)
                    control = np.array(episode["control"])  # (8,)  # control[:-1]  # 最后一个维度是夹爪的
                    joint_positions = np.array(episode["joint_positions"])  # (8,) # 最后一个维度是夹爪的
                    joint_velocities = np.array(episode["joint_velocities"])  # (8,)
                    gripper_position = np.array(episode["gripper_position"])  # (1,)
                    r = R.from_quat(ee_quat)
                    euler_angles = r.as_euler(cal_euler_order, degrees=use_degrees)  # 默认返回 [yaw, pitch, roll]，单位是弧度

                except Exception as e:
                    print(f"[ERROR] Failed to process {frame_path}: {e}")
                    failed_files.append(frame_path)
                    continue

                ### 之前的版本
                # state = joint_positions[:]
                # actions =  control[:]

                state = joint_positions[:]
                actions = joint_positions.copy()
                actions[-1] = control[-1]


                if demo_saved_num < args.demo_num and args.save_demo:
                    demo_saved_num += 1
                    demo_dir = os.path.join(DEMO_VISUALIZE_DIR, f"{task_name}_{traj_name}")
                    os.makedirs(demo_dir, exist_ok=True)

                    ## 确保视觉上展示的图片是正常的
                    if convert_bgr_to_rgb:
                        save_image_pil(os.path.join(demo_dir, f"rgb1_{step_num:04d}_image.png"), rgb1)
                        save_image_pil(os.path.join(demo_dir, f"rgb2_{step_num:04d}_wrist_image.png"), rgb2)
                    else:
                        cv2.imwrite(os.path.join(demo_dir, f"rgb1_{step_num:04d}_image.png"), rgb1)
                        cv2.imwrite(os.path.join(demo_dir, f"rgb2_{step_num:04d}_wrist_image.png"), rgb2)


                    stat_path = os.path.join(demo_dir, f"{step_num:04d}.txt")
                    with open(stat_path, "w") as f:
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