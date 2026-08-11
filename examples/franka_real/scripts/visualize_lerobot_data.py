
import os
from pathlib import Path

import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from openpi.training import config as _config
from PIL import Image
from tqdm import tqdm

"""
这个用来可视化一下处理好的数据
"""

ORI_DATA_DIR = "/home/jusheng/openpi/datasets/real_robot" # 原始的数据
RAW_DATASET_NAMES = ["oreo2"]

REPO_NAME = "real_robot_oreo2"

# 处理成lerobot格式的数据集
processed_data_path = HF_LEROBOT_HOME / REPO_NAME


base_save_dir = Path("/home/jusheng/openpi/temp_visualize")

def save_image(image_1, save_path=None):
    # 转换为 NumPy
    if isinstance(image_1, torch.Tensor):
        img = image_1.detach().cpu().numpy()  # Tensor -> NumPy
    else:
        img = image_1

    # 处理维度 (C, H, W) -> (H, W, C)
    if img.ndim == 3 and img.shape[0] in [1, 3]:
        img = np.transpose(img, (1, 2, 0))
    elif img.ndim == 4:  # (B, C, H, W) -> 取第一个 batch
        img = np.transpose(img[0], (1, 2, 0))

    # 处理灰度图 (H, W, 1) -> (H, W)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img.squeeze(-1)

    # 确保数据范围在 [0, 255]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 1)
        img = (img * 255).astype(np.uint8)

    # 转换为 PIL 并保存
    img_pil = Image.fromarray(img)
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img_pil.save(save_path)
    return img_pil



def visualize_data():
    ### 注意处理好之后的数据就利用 openpi 提供的代码进行读取
    config  = _config.get_config("pi0_franka_oreo")
    data_config = config.data.create(config.assets_dirs, config.model)

    dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(data_config.repo_id)

    dataset = lerobot_dataset.LeRobotDataset(
        data_config.repo_id,
        delta_timestamps={
            key: [t / dataset_meta.fps for t in range(config.model.action_horizon)] for key in data_config.action_sequence_keys
        },
    )

    for n_epi in tqdm(range(dataset.num_episodes), desc="Episode Progress"):

        n_episode_start = dataset.episode_data_index['from'][n_epi]
        n_episode_end = dataset.episode_data_index['to'][n_epi]

        all_image_frames = []
        all_wrist_image_frames = []

        for i in tqdm(range(n_episode_start, n_episode_end), desc=f"Episode {n_epi+1} Frame Progress", leave=False):

            step_i_data = dataset[i]
            image = step_i_data["image"]

            wrist_image = step_i_data["wrist_image"]
            image_save_path = base_save_dir / "image" / f"episode_{n_epi}-image_{i}.png"
            wrist_image_save_path = base_save_dir / "wrist_image" / f"episode_{n_epi}-wrist_image_{i}.png"

            # image = save_image(image, image_save_path)
            # wrist_image = save_image(wrist_image, wrist_image_save_path)

            image = save_image(image)
            wrist_image = save_image(wrist_image)
            all_image_frames.append(image)
            all_wrist_image_frames.append(wrist_image)

        # gif_path = base_save_dir / f"episode_{n_epi}-image.gif"
        # all_image_frames[0].save(
        #     gif_path,
        #     save_all=True,
        #     append_images=all_image_frames[1:],
        #     duration=50,  # 每帧间隔 (毫秒)
        #     loop=0         # 无限循环
        # )
        # wrist_image_gif_path = base_save_dir / f"episode_{n_epi}-wrist_image.gif"
        # all_wrist_image_frames[0].save(
        #     wrist_image_gif_path,
        #     save_all=True,
        #     append_images=all_wrist_image_frames[1:],
        #     duration=20,  # 每帧间隔 (毫秒)
        #     loop=0         # 无限循环
        # )




if __name__ =="__main__":
    visualize_data()
