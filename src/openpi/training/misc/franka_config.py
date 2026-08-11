"""Franka real-robot training configs for pi0 and pi0.5 only.

This module is intentionally separate from the main config registry. It keeps
the Franka data contract and experiment names in one place without importing
any custom model family or machine-specific asset path.
"""

import dataclasses
import pathlib
from typing import Literal

from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.policies import franka_policy
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders

_PI0_WEIGHTS = "gs://openpi-assets/checkpoints/pi0_base/params"
_PI05_WEIGHTS = "gs://openpi-assets/checkpoints/pi05_base/params"
_PI0_FOUR_TASK_CHECKPOINT = (
    "checkpoints/pi0_franka_short_wo_pull_drawer/pi0_franka_short_wo_pull_drawer_exp1/19999"
)
_PI05_FOUR_TASK_CHECKPOINT = (
    "checkpoints/pi05_franka_short_wo_pull_drawer/pi05_franka_short_wo_pull_drawer_exp1/19999"
)
_POLICY_METADATA = {
    "robot": "franka",
    "action_space": "joint",
    "state_space": "joint",
    "use_quat": False,
    "cal_euler_order": "zyx",
    "use_degrees": False,
}


def get_franka_configs():
    """Return portable pi0/pi0.5 Franka configs.

    Imports from ``openpi.training.config`` stay local to avoid a circular
    import while the global config registry is being constructed.
    """
    from openpi.training.config import AssetsConfig  # noqa: PLC0415
    from openpi.training.config import DataConfig  # noqa: PLC0415
    from openpi.training.config import DataConfigFactory  # noqa: PLC0415
    from openpi.training.config import ModelTransformFactory  # noqa: PLC0415
    from openpi.training.config import TrainConfig  # noqa: PLC0415

    @dataclasses.dataclass(frozen=True)
    class LeRobotFrankaDataConfig(DataConfigFactory):
        """Adapt a LeRobot Franka dataset to the real-robot policy contract."""

        action_space: Literal["joint", "ee"] = "joint"
        num_views: Literal[2, 3] = 2
        extra_delta_transform: bool = True

        @override
        def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
            if model_config.model_type not in (_model.ModelType.PI0, _model.ModelType.PI05):
                raise ValueError(f"Franka configs only support pi0 and pi0.5, got {model_config.model_type}.")

            repack_mapping = {
                "observation/image": "image",
                "observation/wrist_image": "wrist_image",
                "observation/state": "state",
                "actions": "actions",
                "prompt": "prompt",
            }
            if self.num_views == 3:
                repack_mapping["observation/second_image"] = "second_image"

            output_transform = (
                franka_policy.FrankaJointOutputs()
                if self.action_space == "joint"
                else franka_policy.FrankaEEOutputs()
            )
            data_transforms = _transforms.Group(
                inputs=[
                    franka_policy.FrankaInputs(
                        model_type=model_config.model_type,
                        num_views=self.num_views,
                    )
                ],
                outputs=[output_transform],
            )

            if self.extra_delta_transform:
                # Joint: 7 relative arm dimensions + 1 absolute gripper.
                # EE: 6 relative pose dimensions + 1 absolute gripper.
                relative_dims = 7 if self.action_space == "joint" else 6
                delta_action_mask = _transforms.make_bool_mask(relative_dims, -1)
                data_transforms = data_transforms.push(
                    inputs=[_transforms.DeltaActions(delta_action_mask)],
                    outputs=[_transforms.AbsoluteActions(delta_action_mask)],
                )

            return dataclasses.replace(
                self.create_base_config(assets_dirs, model_config),
                repack_transforms=_transforms.Group(
                    inputs=[_transforms.RepackTransform(repack_mapping)]
                ),
                data_transforms=data_transforms,
                model_transforms=ModelTransformFactory()(model_config),
            )

    def data_config(
        repo_id: str | list[str],
        *,
        asset_id: str | None = None,
        assets_dir: str | None = None,
    ) -> LeRobotFrankaDataConfig:
        return LeRobotFrankaDataConfig(
            repo_id=repo_id,
            assets=AssetsConfig(asset_id=asset_id, assets_dir=assets_dir),
            base_config=DataConfig(prompt_from_task=True),
            action_space="joint",
            num_views=2,
            extra_delta_transform=True,
        )

    def pi0_train_config(
        name: str,
        repo_id: str | list[str],
        *,
        num_train_steps: int,
        keep_period: int,
        asset_id: str | None = None,
        assets_dir: str | None = None,
        weight_path: str = _PI0_WEIGHTS,
    ) -> TrainConfig:
        return TrainConfig(
            name=name,
            model=pi0_config.Pi0Config(),
            data=data_config(repo_id, asset_id=asset_id, assets_dir=assets_dir),
            weight_loader=weight_loaders.CheckpointWeightLoader(weight_path),
            num_train_steps=num_train_steps,
            keep_period=keep_period,
            policy_metadata=dict(_POLICY_METADATA),
        )

    def pi05_train_config(
        name: str,
        repo_id: str | list[str],
        *,
        num_train_steps: int,
        keep_period: int,
        asset_id: str | None = None,
        assets_dir: str | None = None,
        weight_path: str = _PI05_WEIGHTS,
    ) -> TrainConfig:
        return TrainConfig(
            name=name,
            model=pi0_config.Pi0Config(pi05=True, action_horizon=10),
            data=data_config(repo_id, asset_id=asset_id, assets_dir=assets_dir),
            weight_loader=weight_loaders.CheckpointWeightLoader(weight_path),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            ema_decay=0.999,
            num_train_steps=num_train_steps,
            keep_period=keep_period,
            policy_metadata=dict(_POLICY_METADATA),
        )

    configs = [
        # Main multitask Franka datasets.
        pi0_train_config("pi0_franka_short", "franka_short", num_train_steps=20_000, keep_period=2_500),
        pi05_train_config("pi05_franka_short", "franka_short", num_train_steps=20_000, keep_period=2_500),
        pi0_train_config("pi0_franka_long", "franka_long", num_train_steps=30_000, keep_period=5_000),
        pi05_train_config("pi05_franka_long", "franka_long", num_train_steps=30_000, keep_period=5_000),
        pi0_train_config(
            "pi0_franka_short_wo_pull_drawer",
            "franka_short_wo_pull_drawer",
            num_train_steps=20_000,
            keep_period=5_000,
            asset_id="franka_short",
        ),
        pi05_train_config(
            "pi05_franka_short_wo_pull_drawer",
            "franka_short_wo_pull_drawer",
            num_train_steps=20_000,
            keep_period=5_000,
            asset_id="franka_short",
        ),
        # Continue the four-task checkpoints on the held-out pull-drawer task.
        # Paths are repository-relative instead of the original machine-specific /home path.
        pi0_train_config(
            "pi0_franka_4short_add_pull_drawer",
            "franka_short_pull_drawer",
            num_train_steps=6_000,
            keep_period=1_000,
            asset_id="franka_short",
            assets_dir=f"{_PI0_FOUR_TASK_CHECKPOINT}/assets",
            weight_path=f"{_PI0_FOUR_TASK_CHECKPOINT}/params",
        ),
        TrainConfig(
            name="pi0_franka_4short_add_pull_drawer_new",
            model=pi0_config.Pi0Config(),
            data=data_config(
                "franka_short_pull_drawer",
                asset_id="franka_short",
                assets_dir=f"{_PI0_FOUR_TASK_CHECKPOINT}/assets",
            ),
            weight_loader=weight_loaders.CheckpointWeightLoader(f"{_PI0_FOUR_TASK_CHECKPOINT}/params"),
            lr_schedule=_optimizer.CosineDecaySchedule(
                warmup_steps=0,
                peak_lr=1.0904e-5,
                decay_steps=6_000,
                decay_lr=2.5e-6,
            ),
            num_train_steps=6_000,
            keep_period=1_000,
            policy_metadata=dict(_POLICY_METADATA),
        ),
        pi05_train_config(
            "pi05_franka_4short_add_pull_drawer",
            "franka_short_pull_drawer",
            num_train_steps=6_000,
            keep_period=1_000,
            asset_id="franka_short",
            assets_dir=f"{_PI05_FOUR_TASK_CHECKPOINT}/assets",
            weight_path=f"{_PI05_FOUR_TASK_CHECKPOINT}/params",
        ),
        # Vegetable-picking pi0.5 tasks.
        pi05_train_config(
            "pi05_franka_pick_pepper_corn",
            "pick_pepper_corn",
            num_train_steps=30_000,
            keep_period=5_000,
        ),
        pi05_train_config(
            "pi05_franka_pick_potato_eggplant",
            "pick_potato_eggplant",
            num_train_steps=30_000,
            keep_period=5_000,
        ),
        pi05_train_config(
            "pi05_franka_pick_carrot_cucumber",
            "pick_carrot_cucumber",
            num_train_steps=30_000,
            keep_period=5_000,
        ),
        pi05_train_config(
            "pi05_franka_pick_vegetables_twice",
            "pick_vegetables_twice",
            num_train_steps=30_000,
            keep_period=5_000,
        ),
        # Additional Franka datasets retained under their established config names.
        pi0_train_config("franka_pickblock", "pickup_blocks_view2", num_train_steps=10_000, keep_period=2_000),
        pi05_train_config(
            "pi05_franka_pickblock",
            "pickup_blocks_view2",
            num_train_steps=10_000,
            keep_period=2_000,
        ),
        pi0_train_config(
            "pi0_franka_push_pick_stack",
            "real_push_pick_stack",
            num_train_steps=30_000,
            keep_period=5_000,
        ),
        pi0_train_config("franka_pai", "pai_joint", num_train_steps=10_000, keep_period=2_000),
        pi0_train_config("franka_pai2", "pai2_joint", num_train_steps=10_000, keep_period=2_000),
    ]

    for name, repo_id in (("franka_pai_lora", "pai_joint"), ("franka_pai2_lora", "pai2_joint")):
        lora_model = pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        )
        configs.append(
            TrainConfig(
                name=name,
                model=lora_model,
                data=data_config(repo_id),
                weight_loader=weight_loaders.CheckpointWeightLoader(_PI0_WEIGHTS),
                freeze_filter=lora_model.get_freeze_filter(),
                ema_decay=None,
                num_train_steps=10_000,
                keep_period=2_000,
                policy_metadata=dict(_POLICY_METADATA),
            )
        )

    if len({config.name for config in configs}) != len(configs):
        raise ValueError("Franka config names must be unique.")
    return configs
