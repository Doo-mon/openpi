import pathlib

from openpi.models import model as _model
from openpi.training import config as _config

_FRANKA_CONFIG_NAMES = (
    "pi0_franka_short",
    "pi05_franka_short",
    "pi0_franka_long",
    "pi05_franka_long",
    "pi0_franka_short_wo_pull_drawer",
    "pi05_franka_short_wo_pull_drawer",
    "pi0_franka_4short_add_pull_drawer",
    "pi0_franka_4short_add_pull_drawer_new",
    "pi05_franka_4short_add_pull_drawer",
    "pi05_franka_pick_pepper_corn",
    "pi05_franka_pick_potato_eggplant",
    "pi05_franka_pick_carrot_cucumber",
    "pi05_franka_pick_vegetables_twice",
    "franka_pickblock",
    "pi05_franka_pickblock",
    "pi0_franka_push_pick_stack",
    "franka_pai",
    "franka_pai2",
    "franka_pai_lora",
    "franka_pai2_lora",
)


def test_migrated_franka_configs_only_use_pi_models():
    configs = [_config.get_config(name) for name in _FRANKA_CONFIG_NAMES]

    assert configs
    assert {config.model.model_type for config in configs} <= {
        _model.ModelType.PI0,
        _model.ModelType.PI05,
    }
    assert "pi0_franka_short" in {config.name for config in configs}
    assert "pi05_franka_short" in {config.name for config in configs}
    assert "pi05_franka_pickblock" in {config.name for config in configs}
    assert all(config.policy_metadata["robot"] == "franka" for config in configs)


def test_franka_configs_have_no_machine_specific_asset_directory():
    configs = [_config.get_config(name) for name in _FRANKA_CONFIG_NAMES]
    asset_dirs = [config.data.assets.assets_dir for config in configs if config.data.assets.assets_dir is not None]
    assert all(not pathlib.PurePath(path).is_absolute() for path in asset_dirs)
