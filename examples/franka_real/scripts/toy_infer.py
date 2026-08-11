import dataclasses
import os

import dm_env
import lerobot.common.datasets.lerobot_dataset as lerobot_dataset
import numpy as np
import torch
import tyro
from openpi.training import config as _config
from openpi_client import action_chunk_broker
from openpi_client import websocket_client_policy as _websocket_client_policy
from openpi_client.runtime import environment as _environment
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime.agents import policy_agent as _policy_agent
from PIL import Image
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm
from typing_extensions import override

"""
这个用来读取一条轨迹的真实数据 然后调用策略模型进行推理 查看一下与原始数据的差距


# 按照默认的来
python examples/franka_real/toy_infer.py --port 8001 --config_name franka_pai_lora  --action_space joint

python examples/franka_real/toy_infer.py --port 8000 --config_name pi0_chips_ee_rel --action_space ee

python examples/franka_real/toy_infer.py --port 8001  --config_name pi0_chips_joint_rel --action_space joint


"""


## 新保存的数据集名称
# REPO_NAME = "real_robot_oreo2" #  libero real_robot real_robot_oreo2 real_robot_oreo2_ee real_robot_oreo2_new
# 处理成lerobot格式的数据集
# processed_data_path = HF_LEROBOT_HOME / REPO_NAME
@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8000

    action_horizon: int = 1
    max_hz: int = 30
    num_episodes: int = 1
    max_episode_steps: int = 1500

    skip_steps :int = 0 # 跳过前面一些步 避免过于不稳定


    save_actions: bool = True # 是否将某一条轨迹保存的action 保存下来用于重放
    save_dir : str = "outputs/franka_openloop"
    action_space : str = "ee" # joint  ee
    with_gripper : bool = True # 是否考虑将夹爪的值进行计算和保存

    select_start_index : int = -1 # 指定测试某一条轨迹 默认从0开始
    config_name : str = "pi0_chips_ee_rel" # # pi0_libero pi0_franka_oreo


class ToyEnv(_environment.Environment):

    def __init__(self, config_name,
                    save_actions=False,
                    save_dir="outputs/franka_openloop",
                    action_space = "joint",
                    skip_steps :int= -1,
                    select_start_index :int=-1,
                    with_gripper:bool = True,
                    ):
        super().__init__()

        config  = _config.get_config(config_name)
        data_config = config.data.create(config.assets_dirs, config.model)
        dataset_meta = lerobot_dataset.LeRobotDatasetMetadata(data_config.repo_id)
        self.dataset = lerobot_dataset.LeRobotDataset(
            data_config.repo_id,
            delta_timestamps={key: [t / dataset_meta.fps for t in range(config.model.action_horizon)] for key in data_config.action_sequence_keys},
        )

        self.total_episodes_num = self.dataset.num_episodes

        self._ts = None
        self.statis = 0
        self.save_actions = save_actions
        self.save_dir = save_dir
        if self.save_actions:
            os.makedirs(self.save_dir, exist_ok=True)
        self.action_space = action_space
        self.action_list = []
        self.origin_action_list = []
        self.with_gripper = with_gripper

        self.now_episode = (select_start_index - 1) if select_start_index > -1 else -1  # 调用reset之后就会变为0
        self.skip_steps = skip_steps if skip_steps > 0 else 0


    def new_episode(self,):
        self.now_episode += 1
        self.now_epi_start_index = self.dataset.episode_data_index['from'][self.now_episode]
        self.now_epi_end_index = self.dataset.episode_data_index['to'][self.now_episode]
        self.now_step_index = int(self.now_epi_start_index) # 这个纪录全局的 step_index

        self.statis = 0 # 记录一个轨迹的统计值
        self.step_n = 0 # 这个记录单个epi里面的step


    @override
    def reset(self) -> None:
        self.new_episode()
        self._ts = dm_env.TimeStep(step_type=dm_env.StepType.FIRST,reward=0,discount=None,observation=self.get_observation())


    @override
    def is_episode_complete(self) -> bool:
        if self.now_step_index == self.now_epi_end_index:
            self.statis = self.statis / (self.step_n + 1 - self.skip_steps)
            if self.save_actions:
                arrays_np = np.array(self.action_list)
                origin_action_np = np.array(self.origin_action_list)
                if self.with_gripper:
                    file_name = f'{self.save_dir}/episode_{self.now_episode}-mse_{self.statis:.5f}-{self.action_space}.npy'
                    origin_file_name = f'{self.save_dir}/origin_episode_{self.now_episode}-mse_{self.statis:.5f}-{self.action_space}.npy'
                else:
                    file_name = f'{self.save_dir}/episode_{self.now_episode}-mse_{self.statis:.5f}-{self.action_space}--no_gripper.npy'
                    origin_file_name = f'{self.save_dir}/origin_episode_{self.now_episode}-mse_{self.statis:.5f}-{self.action_space}--no_gripper.npy'
                np.save(file_name, arrays_np)
                np.save(origin_file_name, origin_action_np)

            print(f"Total mse is {self.statis}")
            return True
        return False


    @override
    def get_observation(self) -> dict:
        step_i_data = self.dataset[self.now_step_index]

        image = to_numpy(step_i_data["image"])
        wrist_image = to_numpy(step_i_data["wrist_image"])
        state = to_numpy(step_i_data["state"])
        prompt = to_numpy(step_i_data["task"])


        return {
            "observation/state": state,
            "observation/image": image,
            "observation/wrist_image": wrist_image,
            "prompt": prompt,
        }


    @override
    def apply_action(self, action: dict) -> None:

        if self.step_n < self.skip_steps:
            print(f" ----------------- episode {self.now_episode}  step {self.step_n} ----------------- ")
            print(" skip this step ")
            self.now_step_index += 1
            self.step_n += 1
            self._ts = dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=0, discount=None, observation=self.get_observation())
            return


        step_i_data = self.dataset[self.now_step_index]

        if self.with_gripper:
            origin_action = to_numpy(step_i_data["actions"][0][:])
            policy_action = action["actions"]
            print(f" ----------------- episode {self.now_episode}  step {self.step_n}  with gipper----------------- ")
        else:
            origin_action = to_numpy(step_i_data["actions"][0][:-1])
            policy_action = action["actions"][-1]
            print(f" ----------------- episode {self.now_episode}  step {self.step_n}  w/o gripper----------------- ")

        print(f" origin action {origin_action}")
        print(f" policy action {policy_action}")

        mse = np.mean((origin_action - policy_action) ** 2)
        self.statis += mse
        print(f" mse {mse}")

        if self.save_actions:
            self.origin_action_list.append(origin_action)
            self.action_list.append(policy_action)

        # 执行完一次action 之后 步数更新
        self.step_n += 1
        self.now_step_index += 1
        self._ts = dm_env.TimeStep(step_type=dm_env.StepType.MID, reward=0, discount=None, observation=self.get_observation())


def to_numpy(t):
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return t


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


def main(args: Args) -> None:
    ws_client_policy = _websocket_client_policy.WebsocketClientPolicy(host=args.host, port=args.port,)
    metadata = ws_client_policy.get_server_metadata()

    print(" ============================ metadata ============================ ")
    print(metadata)

    env = ToyEnv(
        config_name = args.config_name,
        save_actions = args.save_actions,
        select_start_index = args.select_start_index,
        save_dir = args.save_dir,
        action_space = args.action_space,
        skip_steps = args.skip_steps,
        with_gripper = args.with_gripper,
        )


    agent = _policy_agent.PolicyAgent(policy=action_chunk_broker.ActionChunkBroker(policy=ws_client_policy, action_horizon=args.action_horizon))

    runtime = _runtime.Runtime(
        environment = env,
        agent = agent,
        subscribers = [],
        max_hz = args.max_hz,
        num_episodes = args.num_episodes,
        max_episode_steps = args.max_episode_steps,
    )

    runtime.run()


if __name__ =="__main__":
    main(tyro.cli(Args))
