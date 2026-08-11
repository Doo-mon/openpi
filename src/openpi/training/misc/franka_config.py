"""Standard Franka real-robot training configs for pi0 and pi0.5.

This module is intentionally separate from the main config registry. It keeps
the Franka data contract and experiment names in one place without importing
any custom model family or machine-specific asset path. RTC variants live in
``rtc_franka_config.py`` so their asynchronous-training contract is explicit.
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
_POLICY_METADATA = {
    "robot": "franka",
    "action_space": "joint",
    "action_dim": 8,
    "state_space": "joint",
    "use_quat": False,
    "cal_euler_order": "zyx",
    "use_degrees": False,
}


def _make_policy_metadata(action_horizon: int) -> dict:
    return {**_POLICY_METADATA, "action_horizon": action_horizon}


def get_franka_configs():
    """Return portable pi0/pi0.5 Franka configs.

    Imports from ``openpi.training.config`` stay local to avoid a circular
    import while the global config registry is being constructed.
    """
    from openpi.training.config import AssetsConfig
    from openpi.training.config import DataConfig
    from openpi.training.config import DataConfigFactory
    from openpi.training.config import ModelTransformFactory
    from openpi.training.config import TrainConfig

    @dataclasses.dataclass(frozen=True)
    class LeRobotFrankaDataConfig(DataConfigFactory):
        """Adapt a LeRobot Franka dataset to the real-robot policy contract."""

        action_space: Literal["joint", "ee"] = "joint"
        num_views: Literal[2, 3] = 2
        extra_delta_transform: bool = True
        # Variant config modules can append training-only transforms without
        # duplicating the Franka observation and action conversion pipeline.
        additional_input_transforms: tuple[_transforms.DataTransformFn, ...] = ()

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
                franka_policy.FrankaJointOutputs() if self.action_space == "joint" else franka_policy.FrankaEEOutputs()
            )
            input_transforms: list[_transforms.DataTransformFn] = [
                franka_policy.FrankaInputs(
                    model_type=model_config.model_type,
                    num_views=self.num_views,
                )
            ]
            input_transforms.extend(self.additional_input_transforms)
            data_transforms = _transforms.Group(inputs=input_transforms, outputs=[output_transform])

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
                repack_transforms=_transforms.Group(inputs=[_transforms.RepackTransform(repack_mapping)]),
                data_transforms=data_transforms,
                model_transforms=ModelTransformFactory()(model_config),
            )

    def data_config(
        repo_id: str | list[str],
    ) -> LeRobotFrankaDataConfig:
        return LeRobotFrankaDataConfig(
            repo_id=repo_id,
            assets=AssetsConfig(),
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
    ) -> TrainConfig:
        model = pi0_config.Pi0Config()
        return TrainConfig(
            name=name,
            model=model,
            data=data_config(repo_id),
            weight_loader=weight_loaders.CheckpointWeightLoader(_PI0_WEIGHTS),
            num_train_steps=num_train_steps,
            keep_period=keep_period,
            policy_metadata=_make_policy_metadata(model.action_horizon),
        )

    def pi05_train_config(
        name: str,
        repo_id: str | list[str],
        *,
        num_train_steps: int,
        keep_period: int,
    ) -> TrainConfig:
        model = pi0_config.Pi0Config(pi05=True, action_horizon=10)
        return TrainConfig(
            name=name,
            model=model,
            data=data_config(repo_id),
            weight_loader=weight_loaders.CheckpointWeightLoader(_PI05_WEIGHTS),
            optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
            ema_decay=0.999,
            num_train_steps=num_train_steps,
            keep_period=keep_period,
            policy_metadata=_make_policy_metadata(model.action_horizon),
        )

    configs = [
        # Main multitask Franka datasets.
        pi0_train_config("pi0_franka_short", "franka_short", num_train_steps=20_000, keep_period=2_500),
        pi05_train_config("pi05_franka_short", "franka_short", num_train_steps=20_000, keep_period=2_500),
        pi0_train_config("pi0_franka_long", "franka_long", num_train_steps=30_000, keep_period=5_000),
        pi05_train_config("pi05_franka_long", "franka_long", num_train_steps=30_000, keep_period=5_000),
    ]

    if len({config.name for config in configs}) != len(configs):
        raise ValueError("Franka config names must be unique.")
    return configs
