import numpy as np
import pytest

from openpi.models import model as _model
from openpi.policies import franka_policy


@pytest.mark.parametrize("model_type", [_model.ModelType.PI0, _model.ModelType.PI05])
def test_two_view_inputs(model_type):
    example = franka_policy.make_franka_example(num_views=2)
    result = franka_policy.FrankaInputs(model_type=model_type, num_views=2)(example)

    assert result["state"].shape == (8,)
    assert result["image"]["base_0_rgb"].shape == (224, 224, 3)
    assert not result["image_mask"]["right_wrist_0_rgb"]
    np.testing.assert_array_equal(result["image"]["right_wrist_0_rgb"], 0)


def test_three_view_inputs_accept_chw_images():
    example = franka_policy.make_franka_example(num_views=3)
    example["observation/second_image"] = np.moveaxis(example["observation/second_image"], -1, 0)
    result = franka_policy.FrankaInputs(model_type=_model.ModelType.PI05, num_views=3)(example)

    assert result["image"]["right_wrist_0_rgb"].shape == (224, 224, 3)
    assert result["image_mask"]["right_wrist_0_rgb"]


def test_outputs_preserve_leading_dimensions():
    actions = np.zeros((2, 10, 32), dtype=np.float32)
    assert franka_policy.FrankaJointOutputs()({"actions": actions})["actions"].shape == (2, 10, 8)
    assert franka_policy.FrankaEEOutputs()({"actions": actions})["actions"].shape == (2, 10, 7)


def test_inputs_preserve_rtc_prefix_fields():
    example = franka_policy.make_franka_example(num_views=2)
    example["actions"] = np.zeros((10, 8), dtype=np.float32)
    example["action_prefill_len"] = np.asarray(4, dtype=np.int32)

    result = franka_policy.FrankaInputs(model_type=_model.ModelType.PI05)(example)

    assert result["actions"].shape == (10, 8)
    assert result["action_prefill_len"].item() == 4
