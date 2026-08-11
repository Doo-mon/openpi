import numpy as np
from openpi_client import action_chunk_broker
import pytest

from openpi.policies import aloha_policy
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.training import config as _config


@pytest.mark.manual
def test_infer():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    example = aloha_policy.make_aloha_example()
    result = policy.infer(example)

    assert result["actions"].shape == (config.model.action_horizon, 14)


@pytest.mark.manual
def test_broker():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )

    example = aloha_policy.make_aloha_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (14,)


class _EchoPrefillModel:
    def sample_actions(self, rng, observation, **kwargs):
        del rng, kwargs
        assert np.asarray(observation.action_prefill_len).item() == 2
        return observation.prefill_actions


def test_rtc_prefill_traverses_input_transforms(monkeypatch):
    monkeypatch.setattr(_policy.nnx_utils, "module_jit", lambda fn: fn)

    def input_transform(data):
        # Represents robot coordinates -> normalized model coordinates.
        return {
            "image": {},
            "image_mask": {},
            "state": np.asarray(data["state"], dtype=np.float32),
            "actions": np.asarray(data["actions"], dtype=np.float32) * 2,
        }

    def output_transform(data):
        assert "prefill_actions" not in data
        assert "action_prefill_len" not in data
        return {"actions": np.asarray(data["actions"]) * 10}

    policy = _policy.Policy(
        _EchoPrefillModel(),
        transforms=[input_transform],
        output_transforms=[output_transform],
    )
    raw_actions = np.arange(12, dtype=np.float32).reshape(3, 4)
    result = policy.infer(
        {
            "state": np.zeros(4, dtype=np.float32),
            "actions": raw_actions,
            "action_prefill_len": np.asarray(2, dtype=np.int32),
        }
    )

    np.testing.assert_array_equal(result["actions"], raw_actions * 20)


def test_rtc_prefill_rejects_dropped_actions(monkeypatch):
    monkeypatch.setattr(_policy.nnx_utils, "module_jit", lambda fn: fn)
    policy = _policy.Policy(
        _EchoPrefillModel(),
        transforms=[
            lambda data: {
                "image": {},
                "image_mask": {},
                "state": np.asarray(data["state"], dtype=np.float32),
            }
        ],
    )

    with pytest.raises(ValueError, match="did not produce actions"):
        policy.infer(
            {
                "state": np.zeros(4, dtype=np.float32),
                "action_prefill_len": np.asarray(2, dtype=np.int32),
            }
        )
