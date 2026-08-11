import threading

import numpy as np

from openpi_client import rtc


class _PrefixEchoPolicy:
    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()

    def get_server_metadata(self):
        return {
            "action_horizon": 6,
            "action_dim": 1,
            "rtc": {
                "protocol_version": 1,
                "mode": "training_time_action_conditioning",
                "max_delay_steps": 4,
            },
        }

    def infer(self, observation):
        self.calls.append(observation)
        if len(self.calls) == 1:
            return {"actions": np.arange(6, dtype=np.float32)[:, None]}

        self.started.set()
        self.release.wait(timeout=2)
        prefix = np.asarray(observation["actions"]).copy()
        prefix[2:] = 100 + np.arange(2, 6, dtype=np.float32)[:, None]
        return {"actions": prefix}

    def reset(self):
        pass


def test_rtc_starts_async_inference_and_swaps_at_elapsed_index():
    inner = _PrefixEchoPolicy()
    policy = rtc.RealTimeChunkingPolicy(
        inner,
        min_execution_horizon=2,
        initial_delay_steps=2,
    )

    assert policy.infer({"state": np.zeros(1)})["actions"].item() == 0
    assert inner.calls[0]["action_prefill_len"].item() == 0
    assert inner.calls[0]["actions"].shape == (6, 1)
    assert policy.infer({"state": np.zeros(1)})["actions"].item() == 1
    assert policy.infer({"state": np.zeros(1)})["actions"].item() == 2
    assert inner.started.wait(timeout=2)

    request = inner.calls[1]
    assert request["action_prefill_len"].item() == 2
    np.testing.assert_array_equal(request["actions"][:4, 0], [2, 3, 4, 5])
    np.testing.assert_array_equal(request["actions"][4:, 0], 0)

    inner.release.set()
    policy._pending.future.result(timeout=2)
    result = policy.infer({"state": np.ones(1)})
    # One action elapsed after inference started, so new_chunk[1] is selected.
    assert result["actions"].item() == 3
    assert result["rtc_timing"]["last_delay_steps"] == 1
    assert not result["rtc_timing"]["deadline_missed"]
    policy.close()


def test_rtc_rejects_server_without_matching_metadata():
    class _UnsupportedPolicy:
        def infer(self, observation):
            return {"actions": np.zeros((4, 1))}

    try:
        rtc.RealTimeChunkingPolicy(_UnsupportedPolicy())
    except ValueError as exc:
        assert "does not advertise RTC" in str(exc)
    else:
        raise AssertionError("Expected missing RTC metadata to be rejected")
