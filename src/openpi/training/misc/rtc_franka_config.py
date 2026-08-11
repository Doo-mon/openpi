"""RTC-only Franka training configs for pi0 and pi0.5.

These configs deliberately live outside ``franka_config.py`` so selecting an
RTC experiment is explicit. They reuse the standard Franka data contract and
append only the action-prefix transform required by training-time RTC.
"""

import dataclasses

from openpi import rtc as _rtc
from openpi.rtc import transforms as rtc_transforms
from openpi.training.misc import franka_config

_RTC_MAX_DELAY_STEPS = 8
_RTC_CONFIG_NAMES = (
    ("pi0_franka_short", "pi0_franka_short_rtc"),
    ("pi05_franka_short", "pi05_franka_short_rtc"),
    ("pi0_franka_long", "pi0_franka_long_rtc"),
    ("pi05_franka_long", "pi05_franka_long_rtc"),
)


def with_rtc(base_config, rtc_name: str):
    """Add RTC prefix sampling and protocol metadata to a Franka-compatible config."""
    rtc_data = dataclasses.replace(
        base_config.data,
        additional_input_transforms=(
            *base_config.data.additional_input_transforms,
            rtc_transforms.SampleActionPrefix(_RTC_MAX_DELAY_STEPS),
        ),
    )
    rtc_metadata = {
        **base_config.policy_metadata,
        "rtc": {
            "protocol_version": _rtc.PROTOCOL_VERSION,
            "mode": "training_time_action_conditioning",
            "max_delay_steps": _RTC_MAX_DELAY_STEPS,
        },
    }
    return dataclasses.replace(
        base_config,
        name=rtc_name,
        data=rtc_data,
        policy_metadata=rtc_metadata,
    )


def get_rtc_franka_configs():
    """Return the four Franka configs that train with RTC conditioning."""
    standard_configs = {config.name: config for config in franka_config.get_franka_configs()}
    configs = [with_rtc(standard_configs[base_name], rtc_name) for base_name, rtc_name in _RTC_CONFIG_NAMES]

    if len({config.name for config in configs}) != len(configs):
        raise ValueError("RTC Franka config names must be unique.")
    return configs
