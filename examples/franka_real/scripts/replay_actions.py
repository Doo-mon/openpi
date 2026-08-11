import os
import time

import numpy as np
from franky import JointMotion, JointState, ReferenceType
from scipy.spatial.transform import Rotation as R

from examples.franka_real.franky_robot import FrankaFrankyRobot

"""

"""

base_dir = os.environ.get("FRANKA_ACTION_DIR", "outputs/franka_actions")
action_file_name = "episode_0-mse_0.00005-ee" # episode_0-mse_0.00082-joint
use_quat = False # 模型输出的动作空间是否使用四元数


def replay():
    robot = FrankaFrankyRobot(robot_ip="172.16.0.2")
    actions = np.load(f"{base_dir}/{action_file_name}.npy")

    robot.open()
    robot.home_joints()
    time.sleep(2)

    for i, action in enumerate(actions):
        print(i)
        print(action)

        if "ee" in action_file_name:
            if use_quat:
                ee_t = action[:3]
                ee_q = action[3:7]
            else:
                ee_t = action[:3]
                euler_angles = action[3:6]
                r = R.from_euler('zyx', euler_angles, degrees=False)
                ee_q = r.as_quat()

            target_pose = np.concatenate(ee_t,ee_q)
            print(target_pose)
            robot.set_ee_pose(target_pose)

        elif "joint" in action_file_name:
            robot.set_joints(action[:-1])
            target_joints = JointState(action[:-1])
            if action[-1] > 0.5:
                robot.grasp()

        #time.sleep(2)


if __name__ == "__main__":
    replay()
