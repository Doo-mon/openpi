import datetime
import pickle
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

"""
    定义数据保存的格式
"""

def save_frame(
    folder: Path,
    timestamp: datetime.datetime,
    obs: Dict[str, np.ndarray],
    action: np.ndarray,
    ee_pos: np.ndarray,
    ee_quat: np.ndarray,
    rgb1: np.ndarray,
    depth1: np.ndarray,
    rgb2: np.ndarray,
    depth2: np.ndarray
) -> None:
    """
    保存一帧数据 包括观察数据obs、动作action、末端执行器位置和朝向ee_pos, ee_quat、RGBD 图像。
    """
    print("保存启动成功")

    # 将动作添加到观测数据中
    obs["control"] = action
    obs["ee_pos"] = ee_pos  # 添加末端执行器位置
    obs["ee_quat"] = ee_quat  # 添加末端执行器姿态

    obs["rgb1"] = rgb1  # 添加第一张RGB图像
    obs["depth1"] = depth1  # 添加第一张深度图像
    obs["rgb2"] = rgb2  # 添加第二张RGB图像
    obs["depth2"] = depth2  # 添加第二张深度图像

    folder.mkdir(exist_ok=True, parents=True)
    recorded_file = folder / (timestamp.isoformat().replace(':', '-') + ".pkl")
    with open(recorded_file, "wb") as f:
        pickle.dump(obs, f)  # 使用 pickle 序列化并保存


def save_frame_new(
        folder: Path,
        timestamp: datetime.datetime,
        obs: Dict[str, Any],
        action: np.ndarray,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
        camera_frames: Dict[str, Tuple[np.ndarray, Optional[np.ndarray]]],
        save_detph: bool = False,
        ):

    print("保存启动成功")
    obs["control"] = action
    obs["ee_pos"] = ee_pos  # 添加末端执行器位置
    obs["ee_quat"] = ee_quat  # 添加末端执行器姿态
    obs["camera"] = {}
    for index, (seriail, data) in enumerate(camera_frames.items()):
        rgb, depth = data
        cam_data = {"rgb": rgb}
        if save_detph:
            cam_data["depth"] = depth
        obs["camera"][f"obs_{index}"] = cam_data

    folder.mkdir(exist_ok=True, parents=True)
    recorded_file = folder / (timestamp.isoformat().replace(':', '-') + ".pkl")
    with open(recorded_file, "wb") as f:
        pickle.dump(obs, f)
    print(f"数据已保存到 {recorded_file}")