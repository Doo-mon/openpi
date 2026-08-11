import numpy as np
import pytest

from openpi.rtc import transforms


def test_sample_action_prefix_uses_action_horizon(monkeypatch):
    monkeypatch.setattr(np.random, "randint", lambda upper: upper - 1)
    result = transforms.SampleActionPrefix(max_delay_steps=8)({"state": np.zeros(8), "actions": np.zeros((5, 8))})

    assert result["action_prefill_len"].dtype == np.int32
    assert result["action_prefill_len"].item() == 4


def test_sample_action_prefix_preserves_explicit_length():
    data = {
        "actions": np.zeros((5, 8)),
        "action_prefill_len": np.asarray(2, dtype=np.int32),
    }
    assert transforms.SampleActionPrefix(max_delay_steps=4)(data) is data


def test_sample_action_prefix_rejects_negative_delay():
    with pytest.raises(ValueError, match="non-negative"):
        transforms.SampleActionPrefix(max_delay_steps=-1)
