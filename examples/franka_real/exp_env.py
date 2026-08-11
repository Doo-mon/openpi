import collections
import logging
import time
from typing import List, Optional
import sys

import cv2
import dm_env
import numpy as np
from scipy.spatial.transform import Rotation as R

from examples.franka_real.base_env import BaseEnv
from examples.franka_real.utils import *


class ExpEnv(BaseEnv):
    def __init__(self,
                robot_ip: str = "192.168.3.120", # 172.16.0.2
                task_name: str = "test",
                action_space: str = "joint",
                camera_num: int = 2,
                motion_mode: str  = "abs",
                setup_robots: bool = True,
                smooth_actions: bool = False,
                **kwargs):

        super().__init__(robot_ip=robot_ip, setup_robots=setup_robots, camera_num=camera_num, action_space=action_space,
                motion_mode = motion_mode, is_franky=True, is_ada_multicamera=False, **kwargs)

        self.smooth_actions = smooth_actions
        self.dt = 1
        self.max_episode_steps = kwargs.get("max_episode_steps")

        self.init_task_settings(task_name) ## 设定任务特定的参数
        self._reset_task() ## 重置一些任务参数


    def init_task_settings(self, task_name):
        self.task_name = task_name
        self.task_list = list(TASK_DICT.keys())
        assert self.task_name in self.task_list, "Please check your task_name !"
        self.task_prompt = TASK_DICT[self.task_name]
        self.reset_position_by_task = True  # 根据任务决定起始位置

    ############################### reset ###############################
    def _reset_task(self,):
        self.step_num = 0
        self.help_num = 0

        self.grasp_num = 0
        self.put_num = 0
        self.last_grasp_time = 0
        self.last_put_time = 0

        self.wait_for_grasp = True
        self.wait_for_put = False
        self.task_success = False

        self.final_retry_times = 0

    def _reset_joints(self):
        if self.reset_position_by_task:
            start_joints = START_DICT.get(self.task_name, None)
            if start_joints is not None:
                self.robot.set_joints(start_joints)
            else:
                self.robot.home_joints()
        else:
            self.robot.home_joints() if self.action_space == "joint" else self.robot.home_pose()

    def reset(self, *, fake=False):
        self._reset_task()
        if not fake:
            self._reset_joints()
            self._reset_gripper()
        return dm_env.TimeStep(step_type=dm_env.StepType.FIRST, reward=self.get_reward(), discount=None, observation=self.get_observation())


    ###############################  get ###############################

    def get_task_name(self,):
        return self.task_name

    def get_task_prompt(self,):
        return self.task_prompt

    def get_observation(self):
        obs = collections.OrderedDict()
        obs["gripper_width"] = self.get_gripper_width()
        obs["ee_pose"] = self.get_ee_pose()
        obs["qpos"] = self.get_qpos()
        obs["qvel"] = self.get_qvel()
        obs["images"] = self.get_images()
        obs["prompt"] = self.get_task_prompt()
        return obs


    ############################### set ###############################

    def _step_on_close_door(self, action):
        joints_action = action[:7]
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        # 关门不需要移动夹爪

        # 这个任务暂时很难设置成功条件 先用超时重置
        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_press_button(self, action):
        joints_action = action[:7]
        gripper_action = action[-1]

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if gripper_action > 0.95 and self.wait_for_grasp:
            self.robot.set_gripper(0.0)
            self.wait_for_grasp = False


        # if 85< self.step_num < 95:

        #     for i in range(2):
        #         self.robot.set_ee_pose_relative([0.001, -0.001, 0])
        #         time.sleep(0.1)
        #     obs = self.get_observation()
        #     obs.update({"reset_agent": True})
        #     return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        # 这个任务暂时很难设置成功条件 先用超时重置
        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_pull_drawer(self, action):
        joints_action = action[:7]
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)

        #
        if self.step_num > 200 and self.help_num > 0:
            self.help_num -= 1
            for i in range(10):
                self.robot.set_ee_pose_relative([0, 0.001, 0])
                time.sleep(0.1)

        # 这个任务暂时很难设置成功条件 先用超时重置
        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

    def _step_on_pick_block(self, action):
        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)

        print(gripper_action)
        if gripper_action < 0.1 and (not self.wait_for_grasp):
            time.sleep(1)
            self.robot.open()
            self.wait_for_grasp = True

        elif gripper_action > 0.9 and self.wait_for_grasp and self.step_num > 80:
            time.sleep(1)

            # for i in range(10):
            #     self.robot.set_ee_pose_relative([0, 0, 0.001]) # 向下走 4 厘米的 offset

            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
            if success :
                self.wait_for_grasp = False # 不会再尝试抓取
                self.task_success = True # 这个设置为 true 会直接判定执行完成该条轨迹

            # if self.final_retry_times > 0:
            #     print("Task failed !!! Now try to restart !!!")
            #     self.final_retry_times -= 1
            #     self.robot.set_ee_pose_relative_smooth([-0.04, 0, 0.04], steps=30) # 向上向后位移调整
            #     time.sleep(1)
            #     obs = self.get_observation()
            #     obs.update({"reset_agent": True}) ## TODO: 这个用于控制放弃推理的缓存 action_steps 重新根据当前的 obs 进行推理
            #     return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)
            # else:
            #     print("Task failed !!!")
            #     return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=0, discount=0, observation=self.get_observation())

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())





    def _step_on_stack_block(self, action):
        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if gripper_action > 0.95 and self.step_num > 100 and self.wait_for_grasp:

            # for i in range(10):
            #     self.robot.set_ee_pose_relative([0, 0, 0.003])
            #     time.sleep(0.1)

            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
            if success:
                self.wait_for_grasp = False
                self.wait_for_put = True


                for i in range(20):
                    self.robot.set_ee_pose_relative([0, -0.002, -0.002])
                    time.sleep(0.1)

                # 重置一下缓存的动作
                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        elif gripper_action < 0.1 and self.step_num > 200 and self.wait_for_put:
            self.robot.open()
            self.task_success = True

            ### 完成放置之后向上抬起一段距离再结束 避免碰倒上面的方块
            time.sleep(1)
            for i in range(10):
                self.robot.set_ee_pose_relative([0, 0, -0.003])
                time.sleep(0.1)

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_pick_twice(self, action):
        joints_action = action[:7]
        gripper_action = action[-1]

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        ### first round
        if self.grasp_num + self.put_num < 2:
            print("first round")
            if self.wait_for_grasp and gripper_action > 0.98 and self.step_num > 100:
                time.sleep(1)

                for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, 0.003])
                    time.sleep(0.1)
                success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块

                if success:
                    self.grasp_num += 1
                    self.last_grasp_time = self.step_num
                    self.wait_for_grasp = False
                    self.wait_for_put = True

                else:
                    # 重置一下缓存的动作
                    obs = self.get_observation()
                    obs.update({"reset_agent": True})
                    return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            if self.wait_for_put and gripper_action < 0.15 and self.step_num > 120:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False

                for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, -0.003])
                    time.sleep(0.1)

                time.sleep(0.5)
                for i in range(20):
                    self.robot.set_ee_pose_relative([0, 0.005, -0.002])
                    time.sleep(0.1)

                # 重置一下缓存的动作
                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        ## second
        else:
            print("second round")
            # if self.wait_for_grasp and gripper_action > 0.95 and self.step_num > (200+ self.last_put_time):
            if self.wait_for_grasp and gripper_action > 0.95 and self.step_num > 250 :
                time.sleep(1)
                for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, 0.001])
                    time.sleep(0.1)
                success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块

                if success:
                    self.grasp_num += 1
                    self.wait_for_grasp = False
                    self.wait_for_put = True
                else:
                    # 重置一下缓存的动作
                    obs = self.get_observation()
                    obs.update({"reset_agent": True})
                    return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)


            ### 准备放第二个方块
            if self.wait_for_put and gripper_action < 0.15:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False

                self.task_success = True # 直接判断这个任务成功

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_open_put(self, action):
        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开

        #print(joints_action)
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        ### 第一步：移动
        # 400

        ### 第二步：抓取
        # if gripper_action > 0.95 and self.step_num > 600 and self.wait_for_grasp:

        if gripper_action > 0.95 and self.wait_for_grasp:
            # for i in range(10):
            #     self.robot.set_ee_pose_relative([0, 0, 0.003])
            #     time.sleep(0.1)

            # time.sleep(1)
            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
            if success:
                self.last_grasp_time = self.step_num
                self.wait_for_grasp = False
                self.wait_for_put = True

            # else:
            #     # 重置一下缓存的动作
            #     obs = self.get_observation()
            #     obs.update({"reset_agent": True})
            #     return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)



        ### 第三步：移动到指定的位置开始放
        #if gripper_action < 0.1 and self.step_num > 900 and self.wait_for_put:
        if gripper_action < 0.1  and self.wait_for_put:
            # '''for i in range(10):
            #         self.robot.set_ee_pose_relative([0, 0, -0.003])
            #         time.sleep(0.1)

            # for i in range(10):
            #         self.robot.set_ee_pose_relative([0, 0.002, 0.0])
            #         time.sleep(0.1)'''


            self.put_num += 1
            self.last_put_time = self.step_num
            time.sleep(1)
            self.robot.open()
            self.wait_for_grasp = True
            self.wait_for_put = False

            # 向上抬一下再恢复默认位置
            # for i in range(10):
            #         self.robot.set_ee_pose_relative([0, 0, -0.003])
            #         time.sleep(0.1)

            self.task_success = True # 直接判断这个任务成功


        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_put_close(self, action):
        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        ### 第一步：抓取
        if gripper_action > 0.98 and self.step_num > 80 and self.wait_for_grasp:

            # 抓之前微调
            for i in range(15):
                self.robot.set_ee_pose_relative([0.001, 0.002, 0.003])
                time.sleep(0.1)

            time.sleep(1)
            success = self.robot.grasp(width=0, epsilon_outer=0.1) # 抓 5cm 的方块

            if success:
                self.grasp_num += 1
                self.last_grasp_time = self.step_num
                self.wait_for_grasp = False
                self.wait_for_put = True


        ### 第三步：移动到指定的位置开始放
        if gripper_action < 0.12 and self.step_num > 300 and self.wait_for_put:
            time.sleep(1)
            self.robot.open()
            self.put_num += 1
            self.last_put_time = self.step_num
            self.wait_for_grasp = False # 放完之后不会再放
            self.wait_for_put = False

            # 放之后微调
            for i in range(30):
                self.robot.set_ee_pose_relative([-0.001, -0.001, -0.002])
                time.sleep(0.1)

            obs = self.get_observation()
            obs.update({"reset_agent": True})
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        # if self.step_num == 420:
        #     self.robot.set_gripper(width=0)

        '''
        if 440 < self.step_num < 460:
            for i in range(1):
                self.robot.set_ee_pose_relative([0.000, -0.0005, -0.0005])
                time.sleep(0.1)

            obs = self.get_observation()
            obs.update({"reset_agent": True})
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)
        '''

        # 这个不好判断 让他自然结束
        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_pick_pepper_corn(self, action):
        joints_action = action[:7]
        gripper_action = action[-1]

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        ### first round
        if self.grasp_num + self.put_num < 2:
            print("first round")
            if self.wait_for_grasp and gripper_action > 0.98 and self.step_num > 110:
                time.sleep(1)

                for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, 0.003])
                    time.sleep(0.1)
                success = self.robot.grasp(width=0.03, epsilon_outer=0.1)

                if success:
                    self.grasp_num += 1
                    self.last_grasp_time = self.step_num
                    self.wait_for_grasp = False
                    self.wait_for_put = True

                else:
                    # 重置一下缓存的动作
                    obs = self.get_observation()
                    obs.update({"reset_agent": True})
                    return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            if self.wait_for_put and gripper_action < 0.15 and self.step_num > 120:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False

                for i in range(15):
                    self.robot.set_ee_pose_relative([0, 0, -0.003])
                    time.sleep(0.1)

                time.sleep(0.5)
                for i in range(60):
                    self.robot.set_ee_pose_relative([-0.002, 0.0045, -0.000])
                    time.sleep(0.1)

                # 重置一下缓存的动作
                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        ## second
        else:
            print("second round")
            # if self.wait_for_grasp and gripper_action > 0.95 and self.step_num > (200+ self.last_put_time):
            if self.wait_for_grasp and gripper_action > 0.95 and self.step_num > 220 :
                time.sleep(1)

                for i in range(15):
                    self.robot.set_ee_pose_relative([0, 0, 0.003])
                    time.sleep(0.1)

                success = self.robot.grasp(width=0.03, epsilon_outer=0.1) # 抓 5cm 的方块

                if success:
                    self.grasp_num += 1
                    self.wait_for_grasp = False
                    self.wait_for_put = True
                else:
                    # 重置一下缓存的动作
                    obs = self.get_observation()
                    obs.update({"reset_agent": True})
                    return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)


            if self.wait_for_put and gripper_action < 0.15:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False

                self.task_success = True # 直接判断这个任务成功

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

    def _step_on_pick_carrot_cucumber(self, action):
        joints_action = action[:7]
        gripper_action = action[-1]

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if self.grasp_num + self.put_num < 2:
            print("first round")
            if self.wait_for_grasp and gripper_action > 0.99 and self.step_num > 120:
                time.sleep(1)

                for i in range(15):
                    self.robot.set_ee_pose_relative([0, 0, 0.003])
                    time.sleep(0.1)

                success = self.robot.grasp(width=0.03, epsilon_outer=0.1)

                if success:
                    self.grasp_num += 1
                    self.last_grasp_time = self.step_num
                    self.wait_for_grasp = False
                    self.wait_for_put = True


                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            if self.wait_for_put and gripper_action < 0.15 and self.step_num > 120:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False

                for i in range(15):
                    self.robot.set_ee_pose_relative([0, 0, -0.003])
                    time.sleep(0.1)

                time.sleep(0.2)
                for i in range(50):
                    self.robot.set_ee_pose_relative([-0.002, 0.0045, -0.000])
                    time.sleep(0.1)

                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)
        else:
            print("second round")
            if self.wait_for_grasp and gripper_action > 0.95 and self.step_num > 230 :
                time.sleep(1)

                for i in range(20):
                    self.robot.set_ee_pose_relative([0, 0, 0.0025])
                    time.sleep(0.1)

                success = self.robot.grasp(width=0.02, epsilon_outer=0.1)

                if success:
                    self.grasp_num += 1
                    self.wait_for_grasp = False
                    self.wait_for_put = True

                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            if self.wait_for_put and gripper_action < 0.15:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False
                self.task_success = True

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

    def _step_on_pick_potato_eggplant(self, action):
        joints_action = action[:7]
        gripper_action = action[-1]

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if self.grasp_num + self.put_num < 2:
            print("first round")
            if self.wait_for_grasp and gripper_action > 0.99 and self.step_num > 120:
                time.sleep(1)

                for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, 0.003])
                    time.sleep(0.1)

                success = self.robot.grasp(width=0.06, epsilon_outer=0.1)

                if success:
                    self.grasp_num += 1
                    self.last_grasp_time = self.step_num
                    self.wait_for_grasp = False
                    self.wait_for_put = True


                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            if self.wait_for_put and gripper_action < 0.15 and self.step_num > 120:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False

                for i in range(15):
                    self.robot.set_ee_pose_relative([0, 0, -0.003])
                    time.sleep(0.1)

                time.sleep(0.2)
                for i in range(50):
                    self.robot.set_ee_pose_relative([-0.002, 0.0045, -0.000])
                    time.sleep(0.1)

                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)
        else:
            print("second round")
            if self.wait_for_grasp and gripper_action > 0.95 and self.step_num > 240 :
                time.sleep(1)

                for i in range(15):
                    self.robot.set_ee_pose_relative([0, 0, 0.003])
                    time.sleep(0.1)

                success = self.robot.grasp(width=0.04, epsilon_outer=0.1)

                if success:
                    self.grasp_num += 1
                    self.wait_for_grasp = False
                    self.wait_for_put = True

                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

            if self.wait_for_put and gripper_action < 0.15:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False
                self.task_success = True

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())




    def _step_on_bench(self, action):

        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if gripper_action > 0.4 and self.wait_for_grasp:

            for i in range(10):
                self.robot.set_ee_pose_relative([0, 0, 0.003])
                time.sleep(0.1)

            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
            if success:
                self.wait_for_grasp = False
                self.wait_for_put = True

                for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, -0.002])
                    time.sleep(0.1)

                obs = self.get_observation()
                obs.update({"reset_agent": True})
                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        elif gripper_action < 0.14  and self.wait_for_put:
            self.robot.open()
            self.task_success = True

            for i in range(10):
                    self.robot.set_ee_pose_relative([0, 0, -0.002])
                    time.sleep(0.1)


        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def step(self, action):
        assert len(action) == 8 , f" action len is {len(action) - 1} but joint need 7 !"

        ## TODO: 过滤掉思考的步骤
        # filter_action = [0.09611427, -0.21181402, -0.08260816, -2.40735976,  0.13494229, 2.22074174,  0.77838738,  0.4999005]
        # if np.all(np.abs(filter_action - np.array(action)) < 0.5):
        #     print("thinking...")
        #     return dm_env.TimeStep(step_type=dm_env.StepType.MID,reward=self.get_reward(),discount=None,observation=self.get_observation(),)


        self.step_num += 1
        print(f"step_num : {self.step_num}")
        # total = self.max_episode_steps

        # print(action)
        # print(type(action))
        # 更新单行进度条
        # progress = self.step_num / total
        # bar_length = 30
        # filled = int(bar_length * progress)
        # bar = "█" * filled + "-" * (bar_length - filled)
        # sys.stdout.write(f"\rProgress: |{bar}| {self.step_num}/{total} ({progress*100:.1f}%)")
        # sys.stdout.flush()

        if self.task_name == "pick_block":
            output = self._step_on_pick_block(action)
        elif self.task_name == "stack_block":
            output = self._step_on_stack_block(action)
        elif self.task_name == "close_door":
            output = self._step_on_close_door(action)
        elif self.task_name == "press_button":
            output = self._step_on_press_button(action)
        elif self.task_name == "pull_drawer":
            output = self._step_on_pull_drawer(action)
        elif self.task_name == "pick_object_and_put_in_twice":
            output = self._step_on_pick_twice(action)
        elif self.task_name == "open_drawer_and_put_in_object":
            output = self._step_on_open_put(action)
        elif self.task_name == "put_in_object_and_close_door":
            output = self._step_on_put_close(action)
        elif self.task_name == "bench":
            output = self._step_on_bench(action)
        elif self.task_name == "pick_pepper_corn":
            output = self._step_on_pick_pepper_corn(action)
        elif self.task_name == "pick_carrot_cucumber":
            output = self._step_on_pick_carrot_cucumber(action)
        elif self.task_name == "pick_potato_eggplant":
            output = self._step_on_pick_potato_eggplant(action)


        # if self.step_num >= total:
        #     sys.stdout.write("\n")
        return output




if __name__=="__main__":

    camera_num = 3
    camera_num = 2
    setup_robots = False

    exp_env = ExpEnv(
        setup_robots = setup_robots,
        camera_num = camera_num,
    )
    exp_env.show_images()
    # exp_env.robot.open()
