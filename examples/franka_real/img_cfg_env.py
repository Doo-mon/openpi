import os
import cv2
import collections # 加上这个引用
from datetime import datetime
from typing import List, Optional  # noqa: UP035

import dm_env
import einops
import numpy as np
from openpi_client import image_tools
from openpi_client.runtime import environment as _environment
from typing_extensions import override


from examples.franka_real.bench_env import BenchEnv
from examples.franka_real.exp_env import ExpEnv
from examples.franka_real.interactive_env import InteractiveEnv
from examples.franka_real.pure_exp_env import PureExpEnv
from examples.franka_real.real_env import RealEnv


class FrankaRealEnvironment(_environment.Environment):

    def __init__(
        self,
        reset_position: Optional[List[float]] = None,
        render_height: int = 224,
        render_width: int = 224,
        camera_num = 2,
        action_space = "joint",
        state_space = "joint",
        motion_mode = "abs",
        cal_euler_order = "zyx",
        task_name = "test",
        task_prompt = "pick up something",
        use_quat = False,
        use_degrees = False,
        start_wo_reset = False,
        final_retry_times = 0,
        convert_bgr_to_rgb = False,
        smooth_actions = False,
        # [新增] 接收消除图片的路径参数
        main_erased_dir: str = "/home/jusheng/zjy/test/bench_pick_once_new/bench_pick_once_new_infer_erased_images_output/images",
        second_erased_dir: str = "/home/jusheng/zjy/test/bench_pick_once_new/bench_pick_once_new_infer_second_erased_images_output/images",
        **kwargs,
    ) -> None:

        assert action_space in ("joint", "ee"), f" You can't use {action_space} to control robot !!!"
        assert state_space in ("joint", "ee"), f" You can't use {state_space} as robot state !!!"
        assert motion_mode in ("abs", "rel"), f" You can't set motion mode to {motion_mode} !!!"
        assert camera_num >= 2, f" You need to use more than 2 cameras , instead of {camera_num} !!!"

        modes = [kwargs.get("interactive_mode"), kwargs.get("local_mode"),
                  kwargs.get("bench_mode"), kwargs.get("exp_mode"),
                  kwargs.get("pure_exp_mode"),]
        assert sum(bool(m) for m in modes) <= 1, "you can only use one mode ! (interactive / local / bench / exp)"

        self.use_input_task_prompt = True
        if kwargs.get("interactive_mode"):
            print("[FrankaRealEnvironment] Running in INTERACTIVE mode")
            self._env = InteractiveEnv(
                reset_position = reset_position,
                action_space = action_space,
                motion_mode = motion_mode,
                camera_num = camera_num,
                use_quat = use_quat,
                )

        elif kwargs.get("bench_mode"):
            print("[FrankaRealEnvironment] Running in BENCH mode")
            self._env = BenchEnv(
                action_space=action_space,
                motion_mode = motion_mode,
                camera_num = camera_num,
                use_quat = use_quat,
                cal_euler_order = cal_euler_order,
                use_degrees = use_degrees,
                final_retry_times= final_retry_times,
                )


        elif kwargs.get("local_mode"):
            print("[FrankaRealEnvironment] Running in LOCAL mode")
            raise NotImplementedError()


        elif kwargs.get("exp_mode"):
            print("[FrankaRealEnvironment] Running in EXP mode")
            self._env = ExpEnv(
                task_name = task_name,
                action_space = action_space,
                motion_mode = motion_mode,
                camera_num = camera_num,
                smooth_actions = smooth_actions,
                max_episode_steps = kwargs.get("max_episode_steps", None),
            )
            self.use_input_task_prompt = False # 自动获取任务描述

        elif kwargs.get("pure_exp_mode"):
            print("[FrankaRealEnvironment] Running in PureEXP mode")
            self._env = PureExpEnv(
                task_name = task_name,
                action_space = action_space,
                motion_mode = motion_mode,
                camera_num = camera_num,
                smooth_actions = smooth_actions,
                max_episode_steps = kwargs.get("max_episode_steps", None),
            )
            self.use_input_task_prompt = False # 自动获取任务描述

        else:
            print("[FrankaRealEnvironment] Running in REAL mode")
            self._env = RealEnv(
                reset_position = reset_position,
                action_space = action_space,
                motion_mode = motion_mode,
                camera_num = camera_num,
                use_quat = use_quat,
                cal_euler_order = cal_euler_order,
                use_degrees = use_degrees,
                final_retry_times = final_retry_times,
                smooth_actions = smooth_actions,
                )


        self._camera_num = camera_num
        self._action_space = action_space
        self._state_space = state_space
        self._task_prompt = task_prompt
        self._render_height = render_height
        self._render_width = render_width
        self.convert_bgr_to_rgb = convert_bgr_to_rgb
        self.start_wo_reset = start_wo_reset
        self.check_imgs = False
        self._ts = None

        # [新增] 保存路径配置
        self.main_erased_dir = main_erased_dir
        self.second_erased_dir = second_erased_dir

        # [新增] 缓存机制，防止真机运行时每帧都读硬盘导致卡顿
        self._last_prompt = None
        self._cached_erased_imgs = {}


    # [新增] 辅助函数：从磁盘读取 Erased Image
    def _load_erased_image_from_disk(self, directory, instruction, ref_shape):
        if not directory or not os.path.exists(directory):
            # print(f"[Warning] 目录不存在或未设置: {directory}")
            return np.zeros(ref_shape, dtype=np.uint8)

        # 构造搜索关键字：将空格替换为下划线
        search_key = instruction.strip().replace(" ", "_")

        target_filename = ""
        try:
            # 遍历寻找
            for fname in os.listdir(directory):
                if search_key in fname:
                    target_filename = fname
                    break
        except Exception as e:
            print(f"[Error] 遍历目录失败: {e}")
            return np.zeros(ref_shape, dtype=np.uint8)

        img_path = os.path.join(directory, target_filename) if target_filename else ""

        if img_path and os.path.exists(img_path):
            try:
                # OpenCV 读取默认为 BGR
                erased_img = cv2.imread(img_path)
                if erased_img is None:
                    return np.zeros(ref_shape, dtype=np.uint8)

                # BGR 转 RGB (这里统一转成 RGB，因为 OpenPI 内部通常用 RGB)
                erased_img = cv2.cvtColor(erased_img, cv2.COLOR_BGR2RGB)

                # 强制 Resize 到参考图片的尺寸 (H, W)
                # ref_shape 格式通常是 (C, H, W) 或者 (H, W, C)，需要判断
                target_h, target_w = 0, 0
                if ref_shape[0] == 3: # C H W
                    target_h, target_w = ref_shape[1], ref_shape[2]
                else: # H W C
                    target_h, target_w = ref_shape[0], ref_shape[1]

                if erased_img.shape[:2] != (target_h, target_w):
                    erased_img = cv2.resize(erased_img, (target_w, target_h))

                # 如果参考是 C H W，这里也需要转一下
                if ref_shape[0] == 3:
                    erased_img = einops.rearrange(erased_img, "h w c -> c h w")

                return erased_img
            except Exception as e:
                print(f"[Warning] 图片处理出错 {img_path}: {e}")
                return np.zeros(ref_shape, dtype=np.uint8)
        else:
            return np.zeros(ref_shape, dtype=np.uint8)


    @override
    def reset(self) -> None:
        self._ts = self._env.reset(fake=self.start_wo_reset)
        # 重置缓存
        self._last_prompt = None
        self._cached_erased_imgs = {}


    @override
    def is_episode_complete(self) -> bool:
        if self._ts.step_type == dm_env.StepType.LAST:
             return True
        return False


    @override
    def get_observation(self) -> dict:
        if self._ts is None:
            raise RuntimeError("Timestep is not set. Call reset() first.")

        obs = self._ts.observation

        for k in list(obs["images"].keys()):
            if "_depth" in k:
                del obs["images"][k]

        ### 对获取的相机图像进行一些简单的处理
        for cam_name in obs["images"]:
            # img = image_tools.convert_to_uint8(image_tools.resize_with_pad(obs["images"][cam_name], self._render_height, self._render_width))
            img = image_tools.convert_to_uint8(obs["images"][cam_name])
            if self.convert_bgr_to_rgb:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                rgb = img # 保持原样 (如果输入本身就是RGB或者不需要转换)

            obs["images"][cam_name] = einops.rearrange(rgb, "h w c -> c h w")

        state =  obs["qpos"] if self._state_space == "joint" else obs["ee_pose"]
        state = np.append(state, obs["gripper_width"])

        if self.use_input_task_prompt:
            prompt = self._task_prompt
        else:
            prompt = obs.get("prompt", "Do something.")

        # ================= [新增] 处理 Erased Images (带缓存) =================
        # 只有当 Prompt 发生变化时才去磁盘读取，避免 IO 阻塞控制循环
        if prompt != self._last_prompt:
            print(f"[FrankaRealEnvironment] Loading erased images for prompt: {prompt}")

            # 获取参考尺寸 (使用已处理过的 C H W 格式)
            ref_img_main = obs["images"]["camera_0"]
            erased_main = self._load_erased_image_from_disk(
                self.main_erased_dir, prompt, ref_img_main.shape
            )

            erased_second = None
            if self._camera_num == 3 and "camera_2" in obs["images"]:
                ref_img_second = obs["images"]["camera_2"]
                erased_second = self._load_erased_image_from_disk(
                    self.second_erased_dir, prompt, ref_img_second.shape
                )
            # 如果没有第三个相机，生成一个空的或者不需要
            if erased_second is None:
                # 造一个空的以防万一，或者根据业务逻辑处理
                erased_second = np.zeros_like(ref_img_main)

            self._cached_erased_imgs = {
                "main": erased_main,
                "second": erased_second
            }
            self._last_prompt = prompt

        # 从缓存取数据
        erased_img_main = self._cached_erased_imgs["main"]
        erased_img_second = self._cached_erased_imgs["second"]
        is_erased = np.array([True], dtype=bool)
        # ======================================================================

        if self._camera_num == 3 :
            image = obs["images"]["camera_0"]
            wrist_image = obs["images"]["camera_1"]
            second_image = obs["images"]["camera_2"]
            input_obs = {
                "observation/image": image,
                "observation/wrist_image": wrist_image,
                "observation/state": state,
                "prompt": prompt,
                "observation/second_image": second_image,
                # [新增] 加入到 observation
                "observation/image_erased": erased_img_main,
                "observation/second_image_erased": erased_img_second,
                "is_erased": is_erased
            }

        elif self._camera_num == 2:
            image = obs["images"]["camera_0"]
            wrist_image = obs["images"]["camera_1"]
            input_obs = {
                "observation/image": image,
                "observation/wrist_image": wrist_image,
                "observation/state": state,
                "prompt": prompt,

                # [新增] 加入到 observation (注意：如果是双摄，second_erased 可能是空的或者黑图，看你模型需求)
                "observation/image_erased": erased_img_main,
                "is_erased": is_erased
            }

        if obs.get("reset_agent", False):
            input_obs.update({"reset_agent": True})

        if self.check_imgs:
            print(input_obs.keys())
            self.save_imgs_to_check(input=input_obs, task_name=None)
            self.check_imgs = False

        return input_obs


    @override
    def apply_action(self, action: dict) -> None:
        self._ts = self._env.step(action["actions"])



    def save_imgs_to_check(self, input: dict, task_name: str = None) -> None:
        image = input.get("observation/image", None)
        wrist_image = input.get("observation/wrist_image", None)
        # [新增] 检查 erased image
        erased_image = input.get("observation/image_erased", None)
        second_erased_image = input.get("observation/second_image_erased", None)

        if image is None:
            print(" Warning: Missing image, skip saving.")
            return

        save_dir = os.path.join(os.getcwd(), "check_images")
        os.makedirs(save_dir, exist_ok=True)
        name = task_name if task_name is not None else "default"
        main_path = os.path.join(save_dir, f"{name}_main.png")
        wrist_path = os.path.join(save_dir, f"{name}_wrist.png")
        erased_path = os.path.join(save_dir, f"{name}_erased.png")
        second_erased_path = os.path.join(save_dir, f"{name}_second_erased.png")

        def to_bgr(img):
            if img is None: return None
            if img.ndim == 3 and img.shape[0] in [3, 4]:  # CHW -> HWC
                img = np.transpose(img, (1, 2, 0))
            if img.dtype != np.uint8:
                img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            if img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            return img

        # cv2 要求图像时 bgr 格式的
        # 注意：这里我们假设 get_observation 内部已经统一转成了 RGB CHW，所以保存时需要处理
        cv2.imwrite(main_path, to_bgr(image))
        if wrist_image is not None:
            cv2.imwrite(wrist_path, to_bgr(wrist_image))
        if erased_image is not None:
            cv2.imwrite(erased_path, to_bgr(erased_image))
        if second_erased_image is not None:
            cv2.imwrite(second_erased_path, to_bgr(second_erased_image))

        print(f"Saved example images to check:")
        print(f"   {main_path}")
        print(f"   {wrist_path}")
        print(f"   {erased_path}")
