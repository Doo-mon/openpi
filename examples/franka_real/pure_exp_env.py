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

class PureExpEnv(BaseEnv):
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



    ###############################  根据任务进行设定 ###############################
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
        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_pull_drawer(self, action):
        joints_action = action[:7]
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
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
        elif gripper_action > 0.75 and self.wait_for_grasp:
            time.sleep(1)
            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
            time.sleep(1)
            if success:
                self.wait_for_grasp = False # 不会再尝试抓取
                self.task_success = True # 这个设置为 true 会直接判定执行完成该条轨迹
        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

    def _step_on_stack_block(self, action):
        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)
        if gripper_action > 0.95 and self.step_num and self.wait_for_grasp:
            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
            if success:
                self.wait_for_grasp = False
                self.wait_for_put = True
        elif gripper_action < 0.1 and self.wait_for_put:
            self.robot.open()
            self.task_success = True

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())


    def _step_on_pick_twice(self, action):
        joints_action = action[:7]
        gripper_action = action[-1]
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)
        if self.grasp_num + self.put_num < 2:
            print("first round")
            if self.wait_for_grasp and gripper_action > 0.98:
                success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
                if success:
                    self.grasp_num += 1
                    self.last_grasp_time = self.step_num
                    self.wait_for_grasp = False
                    self.wait_for_put = True

            if self.wait_for_put and gripper_action < 0.15:
                self.put_num += 1
                self.last_put_time = self.step_num
                time.sleep(1)
                self.robot.open()
                self.wait_for_grasp = True
                self.wait_for_put = False
                obs = self.get_observation()

                return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=obs)

        else:
            print("second round")
            if self.wait_for_grasp and gripper_action > 0.95:
                success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块
                if success:
                    self.grasp_num += 1
                    self.wait_for_grasp = False
                    self.wait_for_put = True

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
        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if gripper_action > 0.95 and self.wait_for_grasp:
            success = self.robot.grasp(width=0.05, epsilon_outer=0.1) # 抓 5cm 的方块

            if success:
                self.last_grasp_time = self.step_num
                self.wait_for_grasp = False
                self.wait_for_put = True

        if gripper_action < 0.1  and self.wait_for_put:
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


    def _step_on_put_close(self, action):
        joints_action = action[:7]
        gripper_action = action[-1] ### 默认情况下 夹爪的action为1 表示执行抓取 为0表示松开

        self.move_joints_abs(joints_action, smooth=self.smooth_actions)
        print(gripper_action)

        if gripper_action > 0.98 and self.wait_for_grasp:
            success = self.robot.grasp(width=0, epsilon_outer=0.1) # 抓 5cm 的方块

            if success:
                self.grasp_num += 1
                self.last_grasp_time = self.step_num
                self.wait_for_grasp = False
                self.wait_for_put = True

        if gripper_action < 0.12 and self.wait_for_put:
            time.sleep(1)
            self.robot.open()
            self.put_num += 1
            self.last_put_time = self.step_num
            self.wait_for_grasp = False # 放完之后不会再放
            self.wait_for_put = False
            return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())

        if self.task_success:
            return dm_env.TimeStep(step_type=dm_env.StepType.LAST, reward=self.get_reward(), discount=0, observation=self.get_observation())
        else:
             return dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=self.get_reward(), discount=None, observation=self.get_observation())





    def step(self, action):
        assert len(action) == 8 , f" action len is {len(action) - 1} but joint need 7 !"

        ## TODO: 过滤掉思考的步骤
        # filter_action = [0.09611427, -0.21181402, -0.08260816, -2.40735976,  0.13494229, 2.22074174,  0.77838738,  0.4999005]

        # filter_action = [0.00787149,  0.39460878, -0.00357099, -1.67809928, -0.14856587, 2.17948268,  0.87567698,  0.4999005]
        # if np.all(np.abs(filter_action - np.array(action)) < 0.05):
        #     print("thinking...")
        #     return dm_env.TimeStep(step_type=dm_env.StepType.MID,reward=self.get_reward(),discount=None,observation=self.get_observation(),)

        self.step_num += 1
        print(f"step_num : {self.step_num}")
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

        return output


if __name__=="__main__":
    camera_num = 3
    camera_num = 2
    setup_robots = False
    exp_env = PureExpEnv(
        setup_robots = setup_robots,
        camera_num = camera_num,
    )
    exp_env.show_images()
    # exp_env.robot.open()
