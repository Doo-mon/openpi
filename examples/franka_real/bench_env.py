import collections
import logging
import time
from typing import List, Optional
import sys

import cv2
import dm_env
import numpy as np
from scipy.spatial.transform import Rotation as R

from examples.franka_real.table_serial_tool import TableController

from examples.franka_real.base_env import BaseEnv
from examples.franka_real.utils import *


class BenchEnv(BaseEnv):
    def __init__(self,
                robot_ip: str = "192.168.3.120",
                task_name: str = "test",
                setup_robots: bool = True,
                action_space = "joint",
                camera_num = 2,
                motion_mode = "abs",
                use_quat : bool = False,
                cal_euler_order : str = "zyx",
                use_degrees : bool = False,
                final_retry_times : int = 0,
                **kwargs,
            ):
        super().__init__(robot_ip=robot_ip, setup_robots=setup_robots, camera_num=camera_num, action_space=action_space,
                motion_mode = motion_mode, is_franky=True, is_ada_multicamera=False, **kwargs)

        # self.smooth_actions = smooth_actions
        self.use_quat = use_quat
        self.cal_euler_order = cal_euler_order
        self.use_degrees = use_degrees
        self.dt = 1 # 每次step的时间间隔

        ## table
        table_port = "COM48" if sys.platform.startswith("win") else "/dev/ttyACM0"
        table_baud = 115200
        self.table = TableController(table_port, table_baud)


        ## task
        self.final_retry_times = final_retry_times
        self.wait_for_grasp = True
        self.task_success = False

    ############################### reset ###############################

    def _reset_table(self,):
        self.table.connect()
        self.table.send("open")
        time.sleep(3)
        self.table.send("close")
        time.sleep(3)
        self.table.disconnect()

    def reset(self, *, fake=False):
        if not fake:
            self._reset_joints()
            self._reset_gripper()
            self._reset_table()
        return dm_env.TimeStep(step_type=dm_env.StepType.FIRST, reward=self.get_reward(), discount=None, observation=self.get_observation())


    ###############################  get ###############################

    def get_observation(self):
        obs = collections.OrderedDict()
        obs["gripper_width"] = self.get_gripper_width()
        obs["ee_pose"] = self.get_ee_pose()
        obs["qpos"] = self.get_qpos()
        obs["qvel"] = self.get_qvel()
        obs["images"] = self.get_images()
        return obs


    ############################### task ###############################

    def task_pick_up(self, action):

        if self.action_space == "joint":
            assert len(action) == 8 , f" action len is {len(action)-1} but joint need 7 !"
            joints_action = action[:7]
            if self.motion_mode == "abs":
                self.move_joints_abs(joints_action, smooth=True)
            else:
                raise NotImplementedError()
                self.move_joints_rel(joints_action)

        elif self.action_space == "ee":
            if self.use_quat:
                assert len(action) == 8 , f" action len is {len(action)-1} but ee (with quat) need 7 !"
                ee_t = action[:3]
                ee_q = action[3:7]
            else:
                assert len(action) == 7 , f" action len is {len(action)-1} but ee (w/o quat) need 6 !"
                ee_t = action[:3]
                euler_angles = action[3:6]
                r = R.from_euler(self.cal_euler_order, euler_angles, degrees=self.use_degrees) # 默认 zyx | 不用角度
                ee_q = r.as_quat()

            if self.motion_mode == "abs":
                self.move_ee_abs(ee_t = ee_t, ee_q = ee_q)
            else:
                raise NotImplementedError()
                self.move_ee_rel(delta_ee_t=ee_t, delta_ee_q=ee_q)


        ### 这个是根据训练时gripper维度的输入进行定义 训练时如果用了action的值而不是width的话 就要考虑下面这个
        gripper_action = action[-1]
        # print(gripper_action)

        if gripper_action < 0.1 and (not self.wait_for_grasp) :
            self.robot.open()
            self.wait_for_grasp = True

        elif gripper_action > 0.6 and self.wait_for_grasp:

            ### 抓取前微调末端位置 这个看情况调整
            # time.sleep(4)
            # for i in range(10):
            #     self.robot.set_ee_pose_relative([0, 0, 0.004]) # 向下走 4 厘米的 offset
            # self.robot.set_ee_pose_relative_smooth([0, 0, -0.04], steps=30) # 自己写的相对接口 负的向下

            time.sleep(1)
            success = self.robot.grasp(0.05) # 抓 5cm 的方块

            if success :
                self.wait_for_grasp = False # 不会再尝试抓取
                self.task_success = True # 这个设置为 true 会直接判定执行完成该条轨迹 回到初始化状态


            elif self.final_retry_times > 0:
                # 尝试重新抓取
                print("Task failed !!! Now try to restart !!!")
                self.final_retry_times -= 1
                self.robot.set_ee_pose_relative_smooth([-0.04, 0, 0.04], steps=30) # 向上向后位移调整
                time.sleep(1)

                ## TODO: 这个用于控制放弃推理的缓存 action_steps 重新根据当前的 obs 进行推理
                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            else:
                print("Task failed !!!")
                return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=0, discount=0, observation=self.get_observation())
        task_success = False
        return task_success



    def step(self, action):
        task_success = self.task_pick_up(action)
        if task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


if __name__=="__main__":
    camera_num = 2
    setup_robots = False

    bench_env = BenchEnv(
                       action_space="joint",
                       camera_num=camera_num,
                       motion_mode="abs",
                       setup_robots=setup_robots,
                       )

    bench_env._reset_table()
