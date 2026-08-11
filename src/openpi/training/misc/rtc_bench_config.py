"""RTC variants of the three-view Franka bench training configs."""

from openpi.training.misc import bench_config
from openpi.training.misc import rtc_franka_config


def get_rtc_bench_configs():
    """Return one RTC config for every standard pi0/pi0.5 bench config."""
    configs = [rtc_franka_config.with_rtc(config, f"{config.name}_rtc") for config in bench_config.get_bench_configs()]

    if len({config.name for config in configs}) != len(configs):
        raise ValueError("RTC bench config names must be unique.")
    return configs
