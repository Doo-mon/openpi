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

from PIL import Image
from tqdm import tqdm


import re
import shutil

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import torch
from transformers import (AutoModelForVision2Seq, AutoProcessor,
                          Qwen2_5_VLForConditionalGeneration)

"""
将bench采集的所有数据一起打包在一起   额外加上了caption  这个是pick twice的

conda activate onetwovla # TODO: 现在已经可以在openpi环境里面调用qwen
CUDA_VISIBLE_DEVICES=8 python /home/jusheng/openpi/examples/franka_real/convert_data/convert_bench_all_data_caption2.py --save_demo --overwrite --convert_bgr_to_rgb

"""
MODEL_PATH = "Qwen/Qwen2.5-VL-7B-Instruct"

REPO_NAME = "bench_pick_twice"

FPS = 30

DEMO_VISUALIZE_DIR = f"/home/jusheng/openpi/temp_visualize/{REPO_NAME}"


RAW_DATASET_NAMES= [
                    # "bench_pick_red",
                    # "bench_pick_green",
                    # "bench_pick_blue",
                    # "bench_pick_yellow",
                    # "bench_two_blocks",
                    # "tow_block_new",
                    "three_block",
                    ]

ONE_BLOCK_TASK = ["bench_pick_red", "bench_pick_green", "bench_pick_blue", "bench_pick_yellow",]
TWO_BLOCK_TASK = ["tow_block_new", "bench_two_blocks",]
THREE_BLOCK_TASK = ["three_block",]


# 这个是单层目录形式的 prompt 字典
TASK_DICT = {
    "test": "do something",

    "bench_pick_red": "Pick up the red block and put in the target place.",
    "bench_pick_green": "Pick up the green block and put in the target place.",
    "bench_pick_blue": "Pick up the blue block and put in the target place.",
    "bench_pick_yellow": "Pick up the yellow block and put in the target place.",

    "bench_two_blocks": "auto process",
    "tow_block_new": "auto process",
    "bench_three_blocks":"auto process",
}



RELATION_TO_TEXT = {
    "front":  "in front of",
    "behind": "behind",
    "left":   "to the left of",
    "right":  "to the right of",
    "on":     "on top of",
}

### 注意这次0130新采集的数据的命名有点混乱 直接修改映射
# 这次的前=上次的左
# 这次的后=上次的右
# 这次的左=上次的后
# 这次的右=上次的前
RELATION_TO_TEXT_NEW = {
    "front":   "to the left of",
    "behind":   "to the right of",
    "left":   "behind",
    "right":  "in front of",
    "on":     "on top of",
}

COLOR_TO_TEXT = {
    "blue":   "the blue block",
    "green":  "the green block",
    "red":    "the red block",
    "yellow": "the yellow block",
}

# TODO: 暂时直接用颜色代称
ABC_TO_COLOR = {
    "R": "red",
    "B": "blue",
    "G": "green",
    "Y": "yellow",
}

def parse_three_block_prompt(color: str, relation: str) -> str:
    """
    color: 3-letter string, e.g. "ABC"
    relation: spatial relation between B and A
    """

    assert len(color) == 3, f"Invalid color code: {color}"
    assert relation in RELATION_TO_TEXT, f"Unknown relation: {relation}"

    A, B, C = color[0], color[1], color[2]

    # map ABC -> actual color text
    try:
        objA = COLOR_TO_TEXT[ABC_TO_COLOR[A]]
        objB = COLOR_TO_TEXT[ABC_TO_COLOR[B]]
        objC = COLOR_TO_TEXT[ABC_TO_COLOR[C]]
    except KeyError as e:
        raise ValueError(f"Unknown block id: {e}")

    rel_text = RELATION_TO_TEXT[relation]
    on_text  = RELATION_TO_TEXT["on"]

    prompt = f"Place {objA} in the target area, then place {objB} {rel_text} {objA}, finallly place {objC} {on_text} {objA}. "

    return prompt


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


def parse_new_two_block_prompt(subtask_name: str) -> str:
    parts = subtask_name.split("_")
    assert len(parts) == 3, f"Invalid subtask name: {subtask_name}"

    color1, relation, color2 = parts

    if relation not in RELATION_TO_TEXT:
        raise ValueError(f"Unknown relation: {relation}")

    obj1 = COLOR_TO_TEXT[color1]
    obj2 = COLOR_TO_TEXT[color2]
    rel  = RELATION_TO_TEXT_NEW[relation]

    prompt = f"Place {obj1} {rel} {obj2}."

    return prompt


def get_args():
    parser = argparse.ArgumentParser(description="generate lerobot data for real robot data")
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--data_dir", default="/home/jusheng/openpi/datasets/real_robot")

    parser.add_argument("--skip_frames", default=1, type=int)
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


def main(data_dir, *, overwrite: bool=False, cal_euler_order: str = "zyx", use_degrees:bool =False, skip_frames : int = 0,
         convert_bgr_to_rgb : bool = False,):
    output_path = HF_LEROBOT_HOME / REPO_NAME

    ## 加载 VLM
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, device_map="auto")
        min_pixels = 256*28*28
        max_pixels = 1280*28*28
        processor = AutoProcessor.from_pretrained(MODEL_PATH, use_fast=True, min_pixels=min_pixels, max_pixels=max_pixels)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        exit()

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
        fps=FPS,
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
            "spatial_layout":{
                "dtype": "string",
                "shape": (1,),
                "names": ["spatial_layout"],
            },
            "subtask_decomposition":{
                "dtype": "string",
                "shape": (1,),
                "names": ["subtask_decomposition"],
            }
        },
        image_writer_threads=32,
        image_writer_processes=32,
    )

    failed_files = []

    for task_name in RAW_DATASET_NAMES:

        task_dir = os.path.join(data_dir, task_name)

        if not os.path.isdir(task_dir):
            print(f"Skipping missing folder: {task_dir}")
            continue

        print(f"Processing task: {task_name}")
        print(f"Task directory: {task_dir}")


        if task_name in ONE_BLOCK_TASK:
            pass

        elif task_name in THREE_BLOCK_TASK:

            # 遍历颜色
            for color in sorted(os.listdir(task_dir)):
                color_dir = os.path.join(task_dir, color)
                # 遍历方位
                for relation in sorted(os.listdir(color_dir)):
                    subtask_dir = os.path.join(color_dir, relation)
                    if not os.path.isdir(subtask_dir):
                        continue

                    task_prompt = parse_three_block_prompt(color, relation)
                    demo_saved_num = 0
                    print(f"[Subtask] {color} {relation} -> {task_prompt}")
                    pkl_paths = glob.glob(os.path.join(subtask_dir, "*", "*.pkl"))
                    trajectories = defaultdict(list)
                    for path in pkl_paths:
                        traj_dir = os.path.dirname(path)
                        traj_name = os.path.basename(traj_dir)
                        trajectories[traj_name].append(path)

                    ### 遍历每一条轨迹
                    for traj_name, frames in trajectories.items():
                        print(f"traj: {traj_name} has {len(frames)} frames")
                        step_num = 0
                        this_traj_skip_frames = skip_frames

                        # TODO: 给 caption 用的
                        is_first_frame = True
                        image_inputs = []
                        spatial_layout = None
                        subtask_decomposition = None

                        for frame_path in sorted(frames):
                            ### 跳过前面的一些帧  收集数据的时候刚启动机械臂带来的误差
                            if this_traj_skip_frames > 0:
                                this_traj_skip_frames -= 1
                                print(f"[INFO] Skip Processing: {frame_path} ----- {this_traj_skip_frames}")
                                continue

                            ### 读取原始数据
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
                            #print(rgb2)
                            state = joint_positions[:]
                            actions = joint_positions.copy()
                            actions[-1] = control[-1]

                            ### 新文本的处理
                            if is_first_frame:
                                is_first_frame = False
                                task_context = f"The overall goal is: '{task_prompt}'."
                                # print(task_context)

                                prompt_text = (
                                    f"Analyze the image for a robotic manipulation task. {task_context}\n"
                                    "Please provide the output in two distinct sections:\n\n"
                                    "1. **Spatial Layout**: Describe the spatial layout using concise sentences. "
                                    "Focus on the **relative positions** between objects (e.g., 'X is to the left of Y', 'A is between B and C'). "
                                    "Avoid describing materials or textures, but clearly explain how objects are arranged relative to each other.\n"
                                    "2. **Subtask Decomposition**: List the steps directly as a numbered list. "
                                    "Just write the specific action for each step (e.g., '1. Move the gripper to the white mug.')."
                                )
                                messages = [
                                    {
                                        "role": "user",
                                        "content": [
                                            {"type": "image", "image": "img"},
                                            {"type": "text", "text": prompt_text},
                                        ],
                                    }
                                ]
                                image = rgb2 # 是面对工作区域左侧相机视角
                                if image.dtype != np.uint8:
                                    image = image.astype(np.uint8)
                                image_pil = Image.fromarray(image)
                                image_inputs.append(image_pil)

                                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                                inputs = processor(
                                    text=[text],
                                    images=image_inputs,
                                    padding=True,
                                    return_tensors="pt",
                                )
                                inputs = inputs.to(model.device)
                                generated_ids = model.generate(**inputs, max_new_tokens=256)
                                generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
                                output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)

                                raw_output = output_text[0]  # 因为 batch_decode 返回 list
                                parsed = parse_qwen_output(raw_output)
                                spatial_layout = parsed["spatial_layout"]
                                subtask_decomposition = parsed["subtask_decomposition"]

                                print("Spatial Layout:")
                                print(spatial_layout)

                                print("\nSubtask Decomposition:")
                                print(subtask_decomposition)

                                if (spatial_layout is None) or (subtask_decomposition is None):
                                    print("no caption!!!")
                                    is_first_frame = True
                                    image_inputs = []
                                    spatial_layout = None
                                    subtask_decomposition = None
                                    continue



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
                                    f.write("task: " + task_prompt + "\n\n")
                                    f.write("spatial_layout: " + spatial_layout + "\n\n")
                                    f.write("subtask_decomposition: " + subtask_decomposition + "\n\n")

                            step_num += 1
                            dataset.add_frame({
                                    "image": rgb1,
                                    "wrist_image": rgb2,
                                    "second_image": rgb3,
                                    "state": state.astype(np.float32),
                                    "actions": actions.astype(np.float32),
                                    "task": task_prompt,
                                    "spatial_layout": spatial_layout,
                                    "subtask_decomposition": subtask_decomposition,
                                })
                        dataset.save_episode()

    print("\n===== Processing Summary =====")
    print(f"Failed: {len(failed_files)}")
    print(failed_files)


def parse_qwen_output(text: str):
    """
    从 Qwen 输出中解析 Spatial Layout 和 Subtask Decomposition
    返回 dict
    """
    result = {
        "spatial_layout": None,
        "subtask_decomposition": None,
    }
    text = text.strip()

    # 正则提取两个 section
    spatial_match = re.search(
        r"###\s*Spatial Layout:\s*(.*?)\s*###\s*Subtask Decomposition:",
        text,
        re.S,
    )

    subtask_match = re.search(
        r"###\s*Subtask Decomposition:\s*(.*)",
        text,
        re.S,
    )

    if spatial_match:
        result["spatial_layout"] = spatial_match.group(1).strip()
    if subtask_match:
        result["subtask_decomposition"] = subtask_match.group(1).strip()

    return result


if __name__ == "__main__":
    args = get_args()
    main(args.data_dir, overwrite=args.overwrite, cal_euler_order=args.cal_euler_order,
         use_degrees=args.use_degrees, skip_frames=args.skip_frames,
         convert_bgr_to_rgb=args.convert_bgr_to_rgb,)
