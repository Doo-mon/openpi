import collections
import logging
import time
from typing import List, Optional

import cv2
import dm_env
import numpy as np
from typing_extensions import override

from examples.franka_real.real_env import RealEnv
from examples.franka_real.utils import (FLOOR_2_CATCH_JOINTS, HOME_EE_POSE, HOME_EE_Q, HOME_EE_T,
                   HOME_JOINTS)


class InteractiveEnv(RealEnv):
    def __init__(self,
                action_space = "joint",
                motion_mode = "abs",
                camera_num = 2,
                setup_robots = True,
                use_quat = False,
                **kwargs,
                ):
        super().__init__(action_space = action_space, motion_mode = motion_mode, camera_num = camera_num,
                        setup_robots = setup_robots, use_quat=use_quat, **kwargs)


    @override
    def step(self, action):
        print(f"[待执行动作] joints_action: {action[:7]}")
        confirmed = False

        while not confirmed:
            images = self.get_images()
            img_main = images["image"]
            img_wrist = images["wrist_image"]

            cv2.imshow("Main Camera", img_main)
            cv2.imshow("Wrist Camera", img_wrist)

            key = cv2.waitKey(50) & 0xFF
            if key == ord('y'):  # 用户确认执行
                print("用户确认，执行动作...")
                confirmed = True

            elif key == ord('n'):  # 用户取消动作
                print("用户取消此动作，跳过执行。")
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('0'):  # 回到原始位置
                print("回到原始位置，跳过执行。")
                self.robot.set_joints(HOME_JOINTS)
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('2'):
                print("移动到第二层抓取位置，跳过执行。")
                self.robot.set_joints(FLOOR_2_CATCH_JOINTS)
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('8'):
                print("上")
                self.robot.set_ee_pose_relative([0.01,0,0]) # 上 [0.01,0,0]
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('5'):
                print("下")
                self.robot.set_ee_pose_relative([-0.01,0,0]) # 下 [-0.01,0,0]
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('4'):
                print("左")
                self.robot.set_ee_pose_relative([0,-0.01,0]) # 左 [0, -0.01, 0]
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('6'):
                print("右")
                self.robot.set_ee_pose_relative([0,0.01,0]) # 右 [0, 0.01, 0]
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('+'):
                print("前")
                self.robot.set_ee_pose_relative([0,0,0.01]) # 前 [0,0,0.01]
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('-'):
                print("后")
                self.robot.set_ee_pose_relative([0,0,-0.01]) # 后 [0,0,-0.01]
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('9'):
                print("抓取")
                self.robot.grasp()
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('7'):
                print("松开")
                self.robot.open()
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

            elif key == ord('q'):  # 用户退出
                print("用户退出交互模式。")
                cv2.destroyAllWindows()
                self.is_success = True  # 任务标记完成
                return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())

        joints_action = action[:7]
        self.robot.set_joints(joints_action)
        time.sleep(self.dt)

        images = self.get_images()
        cv2.imshow("Main Camera", images["image"])
        cv2.imshow("Wrist Camera", images["wrist_image"])
        cv2.waitKey(200)  # 等待200ms显示更新画面


        if self.is_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())
