"""Franka bench-task training configs derived from E0dev datasets.

The dataset IDs match the bench converters under ``examples/franka_real``.
Only pi0/pi0.5 configs are included; E0-specific model families are excluded.
"""

import dataclasses

from openpi.training.misc import franka_config

_BENCH_DATASETS = (
    ("pick_once_new", "bench_pick_once_new"),
    ("pick_once_caption", "bench_pick_once_caption"),
    ("pick_twice_caption", "bench_pick_twice_caption"),
    ("pick_spatial", "bench_pick_spatial"),
    ("all_wo_spatial_caption", "bench_all_wo_spatial_caption"),
)
_MODEL_BASE_CONFIGS = (
    ("pi0", "pi0_franka_long"),
    ("pi05", "pi05_franka_long"),
)


def get_bench_configs():
    """Return three-view pi0/pi0.5 configs for representative bench datasets."""
    standard_configs = {config.name: config for config in franka_config.get_franka_configs()}
    configs = []
    for task_name, repo_id in _BENCH_DATASETS:
        for model_name, base_name in _MODEL_BASE_CONFIGS:
            base_config = standard_configs[base_name]
            bench_data = dataclasses.replace(
                base_config.data,
                repo_id=repo_id,
                num_views=3,
            )
            configs.append(
                dataclasses.replace(
                    base_config,
                    name=f"bench_{model_name}_{task_name}",
                    data=bench_data,
                    num_train_steps=30_000,
                    keep_period=5_000,
                )
            )

    if len({config.name for config in configs}) != len(configs):
        raise ValueError("Bench config names must be unique.")
    return configs
