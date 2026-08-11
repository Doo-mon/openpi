"""Asynchronous real-time chunking client for action-prefix-conditioned policies."""

from __future__ import annotations

from collections import deque
import concurrent.futures
import copy
import dataclasses
import logging
from typing import Any, Deque, Dict, Optional

import numpy as np
from typing_extensions import override

from openpi_client import base_policy as _base_policy

_PROTOCOL_VERSION = 1


@dataclasses.dataclass
class _PendingInference:
    future: concurrent.futures.Future
    start_index: int
    requested_prefill_steps: int


class RealTimeChunkingPolicy(_base_policy.BasePolicy):
    """Return one action per control tick while predicting chunks in the background.

    A request starts after ``min_execution_horizon`` actions from the current
    chunk have been consumed. The unexecuted tail is sent to the server as a
    raw action prefix. The server applies its normal robot/action transforms,
    then a training-time-RTC pi0/pi0.5 model conditions on the estimated delay
    prefix. When the response arrives, this wrapper swaps chunks at the number
    of actions that actually elapsed during inference.
    """

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        *,
        min_execution_horizon: int = 2,
        initial_delay_steps: int = 4,
        delay_history_size: int = 8,
        delay_margin_steps: int = 0,
        max_prefill_steps: Optional[int] = None,
        require_server_support: bool = True,
    ) -> None:
        if min_execution_horizon < 1:
            raise ValueError("min_execution_horizon must be at least 1.")
        if initial_delay_steps < 0 or delay_margin_steps < 0:
            raise ValueError("RTC delay estimates must be non-negative.")
        if delay_history_size < 1:
            raise ValueError("delay_history_size must be at least 1.")
        if max_prefill_steps is not None and max_prefill_steps < 0:
            raise ValueError("max_prefill_steps must be non-negative.")

        self._policy = policy
        self._min_execution_horizon = min_execution_horizon
        self._initial_delay_steps = initial_delay_steps
        self._delay_margin_steps = delay_margin_steps
        self._delay_history: Deque[int] = deque([initial_delay_steps], maxlen=delay_history_size)
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="openpi-rtc")

        metadata = self._read_server_metadata(policy)
        rtc_metadata = metadata.get("rtc") if metadata else None
        if require_server_support:
            if not isinstance(rtc_metadata, dict):
                raise ValueError("The policy server does not advertise RTC support. Use an RTC-trained checkpoint.")
            if rtc_metadata.get("protocol_version") != _PROTOCOL_VERSION:
                raise ValueError(
                    f"Unsupported RTC protocol version {rtc_metadata.get('protocol_version')!r}; "
                    f"expected {_PROTOCOL_VERSION}."
                )
            if rtc_metadata.get("mode") != "training_time_action_conditioning":
                raise ValueError(f"Unsupported RTC server mode: {rtc_metadata.get('mode')!r}.")

        server_max = rtc_metadata.get("max_delay_steps") if isinstance(rtc_metadata, dict) else None
        if server_max is not None:
            server_max = int(server_max)
        if max_prefill_steps is None:
            self._max_prefill_steps = server_max
        elif server_max is None:
            self._max_prefill_steps = max_prefill_steps
        else:
            self._max_prefill_steps = min(max_prefill_steps, server_max)

        advertised_horizon = metadata.get("action_horizon") if metadata else None
        self._advertised_horizon = int(advertised_horizon) if advertised_horizon is not None else None
        advertised_action_dim = metadata.get("action_dim") if metadata else None
        self._advertised_action_dim = int(advertised_action_dim) if advertised_action_dim is not None else None
        if require_server_support and (self._advertised_horizon is None or self._advertised_action_dim is None):
            raise ValueError("RTC server metadata must include action_horizon and action_dim.")
        self._server_metadata = metadata

        self._chunk_result: Optional[Dict[str, Any]] = None
        self._chunk_actions: Optional[np.ndarray] = None
        self._chunk_index = 0
        self._prediction_horizon: Optional[int] = None
        self._pending: Optional[_PendingInference] = None
        self._last_delay_steps: Optional[int] = None
        self._last_requested_prefill_steps: Optional[int] = None
        self._deadline_missed = False

    @staticmethod
    def _read_server_metadata(policy: _base_policy.BasePolicy) -> Dict[str, Any]:
        getter = getattr(policy, "get_server_metadata", None)
        if getter is None:
            return {}
        return dict(getter())

    @staticmethod
    def _copy_observation(value):
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, dict):
            return {key: RealTimeChunkingPolicy._copy_observation(item) for key, item in value.items()}
        if isinstance(value, list):
            return [RealTimeChunkingPolicy._copy_observation(item) for item in value]
        if isinstance(value, tuple):
            return tuple(RealTimeChunkingPolicy._copy_observation(item) for item in value)
        return copy.deepcopy(value)

    def get_server_metadata(self) -> Dict[str, Any]:
        return dict(self._server_metadata)

    def _submit_inference(self, observation: Dict) -> concurrent.futures.Future:  # noqa: UP006
        payload = self._copy_observation(observation)
        return self._executor.submit(self._policy.infer, payload)

    def _install_initial_chunk(self, result: Dict[str, Any]) -> None:
        actions = np.asarray(result.get("actions"))
        if actions.ndim < 2:
            raise ValueError(f"RTC requires chunked actions with shape (horizon, dim), got {actions.shape}.")
        horizon = int(actions.shape[0])
        if self._advertised_horizon is not None and horizon != self._advertised_horizon:
            raise ValueError(
                f"Server advertised action_horizon={self._advertised_horizon}, but returned {horizon} actions."
            )
        if self._advertised_action_dim is not None and actions.shape[-1] != self._advertised_action_dim:
            raise ValueError(
                f"Server advertised action_dim={self._advertised_action_dim}, but returned shape {actions.shape}."
            )
        if self._min_execution_horizon >= horizon:
            raise ValueError(
                f"min_execution_horizon ({self._min_execution_horizon}) must be smaller than "
                f"the prediction horizon ({horizon})."
            )
        self._prediction_horizon = horizon
        self._chunk_result = result
        self._chunk_actions = actions
        self._chunk_index = 0

    def _start_inference(self, observation: Dict) -> None:
        assert self._chunk_actions is not None
        assert self._prediction_horizon is not None

        start_index = self._chunk_index
        available_prefix = self._prediction_horizon - start_index
        estimated_delay = max(self._delay_history) + self._delay_margin_steps
        requested_prefill = min(estimated_delay, available_prefix, self._prediction_horizon - 1)
        if self._max_prefill_steps is not None:
            requested_prefill = min(requested_prefill, self._max_prefill_steps)

        prefill_actions = np.zeros_like(self._chunk_actions)
        prefill_actions[:available_prefix] = self._chunk_actions[start_index:]
        payload = self._copy_observation(observation)
        payload["actions"] = prefill_actions
        payload["action_prefill_len"] = np.asarray(requested_prefill, dtype=np.int32)
        self._pending = _PendingInference(
            future=self._submit_inference(payload),
            start_index=start_index,
            requested_prefill_steps=requested_prefill,
        )

    def _finish_inference(self, *, block: bool) -> bool:
        pending = self._pending
        if pending is None or (not block and not pending.future.done()):
            return False

        result = pending.future.result()
        actions = np.asarray(result.get("actions"))
        assert self._prediction_horizon is not None
        if actions.ndim < 2 or actions.shape[0] != self._prediction_horizon:
            raise ValueError(
                f"RTC server changed action horizon: expected {self._prediction_horizon}, got {actions.shape}."
            )

        actual_delay = self._chunk_index - pending.start_index
        if not 0 <= actual_delay < self._prediction_horizon:
            raise RuntimeError(
                f"RTC inference completed outside the action horizon: delay={actual_delay}, "
                f"horizon={self._prediction_horizon}."
            )
        self._deadline_missed = actual_delay > pending.requested_prefill_steps
        if self._deadline_missed:
            logging.warning(
                "RTC inference took %d control steps, beyond its %d-step conditioned prefix.",
                actual_delay,
                pending.requested_prefill_steps,
            )

        self._delay_history.append(actual_delay)
        self._last_delay_steps = actual_delay
        self._last_requested_prefill_steps = pending.requested_prefill_steps
        self._chunk_result = result
        self._chunk_actions = actions
        self._chunk_index = actual_delay
        self._pending = None
        return True

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        if self._chunk_result is None:
            initial_observation = self._copy_observation(obs)
            if self._advertised_horizon is not None and self._advertised_action_dim is not None:
                # Trace the prefix-conditioned JAX path on the initial blocking
                # request. Otherwise the first background request would pay a
                # second compilation cost and could exhaust the current chunk.
                initial_observation["actions"] = np.zeros(
                    (self._advertised_horizon, self._advertised_action_dim), dtype=np.float32
                )
                initial_observation["action_prefill_len"] = np.asarray(0, dtype=np.int32)
            initial_result = self._submit_inference(initial_observation).result()
            self._install_initial_chunk(initial_result)

        self._finish_inference(block=False)
        assert self._prediction_horizon is not None
        if self._chunk_index >= self._prediction_horizon:
            if self._pending is None:
                raise RuntimeError("RTC exhausted its current chunk without an inference request in flight.")
            # The controller holds its last command while this blocks. Under the
            # paper's delay constraint, this fallback is never reached.
            self._finish_inference(block=True)

        if self._pending is None and self._chunk_index >= self._min_execution_horizon:
            self._start_inference(obs)

        assert self._chunk_actions is not None
        assert self._chunk_result is not None
        action_index = self._chunk_index
        result = {key: value for key, value in self._chunk_result.items() if key != "actions"}
        result["actions"] = self._chunk_actions[action_index]
        self._chunk_index += 1
        result["rtc_timing"] = {
            "chunk_index": action_index,
            "inference_pending": self._pending is not None,
            "last_delay_steps": self._last_delay_steps,
            "requested_prefill_steps": self._last_requested_prefill_steps,
            "deadline_missed": self._deadline_missed,
        }
        return result

    @override
    def reset(self) -> None:
        if self._pending is not None:
            try:
                self._pending.future.result()
            except Exception:  # noqa: BLE001
                logging.exception("Discarding a failed RTC inference during reset.")
        self._executor.submit(self._policy.reset).result()
        self._chunk_result = None
        self._chunk_actions = None
        self._chunk_index = 0
        self._prediction_horizon = None
        self._pending = None
        self._last_delay_steps = None
        self._last_requested_prefill_steps = None
        self._deadline_missed = False
        self._delay_history.clear()
        self._delay_history.append(self._initial_delay_steps)

    def close(self) -> None:
        self.reset()
        self._executor.shutdown(wait=True)
