"""Policy transforms for a single-arm Franka robot.

The real-robot client sends two or three RGB views, an 8-D joint state
(7 arm joints plus gripper), and a language prompt. The pi0/pi0.5 models
always expose three image slots, so a missing third view is represented by a
zero image with a false mask.
"""

import dataclasses

import einops
import numpy as np

from openpi import transforms
from openpi.models import model as _model


def make_franka_example(*, num_views: int = 2) -> dict:
    """Create an unbatched example observation for tests and policy setup."""
    if num_views not in (2, 3):
        raise ValueError(f"Franka supports 2 or 3 camera views, got {num_views}.")

    example = {
        "observation/state": np.random.rand(8),
        "observation/image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.random.randint(256, size=(224, 224, 3), dtype=np.uint8),
        "prompt": "do something",
    }
    if num_views == 3:
        example["observation/second_image"] = np.random.randint(256, size=(224, 224, 3), dtype=np.uint8)
    return example


def _parse_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255, 0, 255).astype(np.uint8)
    if image.ndim != 3:
        raise ValueError(f"Expected an HWC or CHW image, got shape {image.shape}.")
    if image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
        image = einops.rearrange(image, "c h w -> h w c")
    if image.shape[-1] != 3:
        raise ValueError(f"Expected a three-channel RGB image, got shape {image.shape}.")
    return image


@dataclasses.dataclass(frozen=True)
class FrankaInputs(transforms.DataTransformFn):
    """Map Franka observations into the image/state fields used by pi0/pi0.5."""

    model_type: _model.ModelType
    num_views: int = 2

    def __call__(self, data: dict) -> dict:
        if self.model_type not in (_model.ModelType.PI0, _model.ModelType.PI05):
            raise ValueError(f"FrankaInputs only supports pi0 and pi0.5, got {self.model_type}.")
        if self.num_views not in (2, 3):
            raise ValueError(f"Franka supports 2 or 3 camera views, got {self.num_views}.")

        base_image = _parse_image(data["observation/image"])
        wrist_image = _parse_image(data["observation/wrist_image"])
        has_third_view = self.num_views == 3
        third_image = _parse_image(data["observation/second_image"]) if has_third_view else np.zeros_like(base_image)

        inputs = {
            "state": np.asarray(data["observation/state"]),
            "image": {
                "base_0_rgb": base_image,
                "left_wrist_0_rgb": wrist_image,
                "right_wrist_0_rgb": third_image,
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.True_ if has_third_view else np.False_,
            },
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "action_prefill_len" in data:
            inputs["action_prefill_len"] = np.asarray(data["action_prefill_len"], dtype=np.int32)
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
        return inputs


@dataclasses.dataclass(frozen=True)
class FrankaEEOutputs(transforms.DataTransformFn):
    """Return 6-D end-effector pose plus the gripper command."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :7]}


@dataclasses.dataclass(frozen=True)
class FrankaJointOutputs(transforms.DataTransformFn):
    """Return seven joint targets plus the gripper command."""

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"])[..., :8]}


# Backward-compatible name used by earlier Franka scripts and checkpoints.
FrankaJointsOutputs = FrankaJointOutputs
