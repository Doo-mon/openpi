import argparse
import pickle
import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict
from franky import *
import numpy as np

robot_ip = "172.16.0.2"
robot = Robot(robot_ip)
robot.relative_dynamics_factor = 0.05

def send_control_to_robot(control: np.ndarray):

    formatted = np.array2string(control, formatter={'float_kind':lambda x: f"{x:.4f}"})
    control = control[:7]
    print(f"[控制] 当前帧控制信号: {formatted}")
    if control.ndim == 1:
        control = control[:, np.newaxis]
    elif control.shape == (7,):
        control = control.reshape(7, 1)

    if control.shape != (7, 1):
        print(f"[错误] 控制数据形状错误: {control.shape}，应为 (7, 1)")
        return

    target_joint_state = JointState(control)
    motion = JointMotion(target_joint_state)

    try:
        print(f"[控制] 发送关节角度: {np.array2string(control.T, formatter={'float_kind':lambda x: f'{x:.4f}'})}")
        robot.move(motion)
    except Exception as e:
        print(f"[错误] 控制失败: {e}")

def replay_trajectory(traj_dir: Path, act: bool = False,interval: float = 0.1):
    """
    回放一个轨迹文件夹下的所有 pkl 帧数据。

    Args:
        traj_dir: 轨迹文件夹路径
        interval: 每帧之间的时间间隔（秒）
    """
    pkl_files = sorted(traj_dir.glob("*.pkl"))
    if not pkl_files:
        print(f"[错误] 没有在 {traj_dir} 中找到任何 .pkl 文件")
        return

    print(f"[信息] 找到 {len(pkl_files)} 帧，开始回放...")

    # 设置图像显示
    plt.ion()
    fig, ax = plt.subplots()
    im = None

    for i, pkl_file in enumerate(pkl_files):
        with open(pkl_file, "rb") as f:
            obs: Dict[str, np.ndarray] = pickle.load(f)

        control = obs.get("control", None)
        if act and (control is not None):
            send_control_to_robot(control)

        if i == 0:
            plt.ion()
            fig, axs = plt.subplots(2, 2, figsize=(10, 8))
            ims = [[None, None], [None, None]]
            titles = [["RGB 1", "Depth 1"], ["RGB 2", "Depth 2"]]

            for row in range(2):
                for col in range(2):
                    axs[row][col].set_title(titles[row][col])
                    axs[row][col].axis("off")
            plt.tight_layout()



        try:
            rgb1 = obs.get("rgb1", None)
            depth1 = obs.get("depth1", None)
            rgb2 = obs.get("rgb2", None)
            depth2 = obs.get("depth2", None)

            if rgb1 is None:
                raise Exception("no data")

        except Exception as e:
            print("use new format data to show pictures !")
            rgb1= obs["camera"]["obs_0"].get("rgb", None)
            depth1 = obs["camera"]["obs_0"].get("depth", None)
            rgb2= obs["camera"]["obs_1"].get("rgb", None)
            depth2 = obs["camera"]["obs_1"].get("depth", None)




        if rgb1 is not None:
            if ims[0][0] is None:
                ims[0][0] = axs[0][0].imshow(rgb1)
            else:
                ims[0][0].set_data(rgb1)

        if depth1 is not None:
            if ims[0][1] is None:
                ims[0][1] = axs[0][1].imshow(depth1, cmap="gray")
            else:
                ims[0][1].set_data(depth1)

        if rgb2 is not None:
            if ims[1][0] is None:
                ims[1][0] = axs[1][0].imshow(rgb2)
            else:
                ims[1][0].set_data(rgb2)

        if depth2 is not None:
            if ims[1][1] is None:
                ims[1][1] = axs[1][1].imshow(depth2, cmap="gray")
            else:
                ims[1][1].set_data(depth2)


        axs[0][0].set_title(f"RGB 1 - Frame {i + 1}/{len(pkl_files)}") # 更新左上角标题为帧编号
        plt.pause(0.001)
        time.sleep(interval)

    print("[完成] 轨迹回放结束。")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay a directory of recorded Franka pickle frames.")
    parser.add_argument("trajectory_path", type=Path)
    parser.add_argument("--act", action="store_true", help="Send recorded controls to the robot.")
    parser.add_argument("--interval", type=float, default=0.1)
    args = parser.parse_args()

    trajectory_path = args.trajectory_path
    if not trajectory_path.exists():
        print(f"[错误] 路径不存在: {trajectory_path}")
    else:
        replay_trajectory(trajectory_path, act=args.act, interval=args.interval)
