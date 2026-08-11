"""Training transforms for training-time real-time chunking (RTC)."""

import dataclasses

import numpy as np

from openpi import transforms


@dataclasses.dataclass(frozen=True)
class SampleActionPrefix(transforms.DataTransformFn):
    """Sample a simulated inference delay and expose it as an action prefix.

    The action chunk itself remains unchanged. The pi0/pi0.5 loss treats the
    first ``action_prefill_len`` actions as clean conditioning tokens and
    computes loss only on the remaining postfix.
    """

    max_delay_steps: int

    def __post_init__(self) -> None:
        if self.max_delay_steps < 0:
            raise ValueError("max_delay_steps must be non-negative.")

    def __call__(self, data: transforms.DataDict) -> transforms.DataDict:
        if "actions" not in data or "action_prefill_len" in data:
            return data

        actions = np.asarray(data["actions"])
        if actions.ndim < 2:
            raise ValueError(f"SampleActionPrefix expects an action chunk, got shape {actions.shape}.")
        action_horizon = actions.shape[-2]
        if action_horizon < 1:
            raise ValueError("SampleActionPrefix requires a non-empty action chunk.")

        # Keep at least one postfix action so every example contributes a
        # denoising target. This also matches the asynchronous RTC constraint.
        max_delay = min(self.max_delay_steps, action_horizon - 1)
        result = dict(data)
        result["action_prefill_len"] = np.asarray(np.random.randint(max_delay + 1), dtype=np.int32)
        return result
