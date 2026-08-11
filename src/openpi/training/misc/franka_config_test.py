import pathlib

import pytest

from openpi.models import model as _model
from openpi.rtc import transforms as rtc_transforms
from openpi.training import config as _config
from openpi.training.misc import franka_config
from openpi.training.misc import rtc_franka_config

_FRANKA_CONFIG_NAMES = (
    "pi0_franka_short",
    "pi05_franka_short",
    "pi0_franka_long",
    "pi05_franka_long",
)
_RTC_FRANKA_CONFIG_NAMES = (
    "pi0_franka_short_rtc",
    "pi05_franka_short_rtc",
    "pi0_franka_long_rtc",
    "pi05_franka_long_rtc",
)
_REMOVED_CONFIG_NAMES = (
    "pi0_franka_4short_add_pull_drawer",
    "pi0_franka_4short_add_pull_drawer_new",
    "pi05_franka_4short_add_pull_drawer",
    "pi05_franka_pick_pepper_corn",
    "pi05_franka_pick_potato_eggplant",
    "pi05_franka_pick_carrot_cucumber",
    "pi05_franka_pick_vegetables_twice",
    "pi0_franka_short_wo_pull_drawer",
    "pi05_franka_short_wo_pull_drawer",
    "franka_pickblock",
    "pi05_franka_pickblock",
    "pi0_franka_push_pick_stack",
    "franka_pai",
    "franka_pai2",
    "franka_pai_lora",
    "franka_pai2_lora",
)


def test_migrated_franka_configs_only_use_pi_models():
    configs = [_config.get_config(name) for name in (*_FRANKA_CONFIG_NAMES, *_RTC_FRANKA_CONFIG_NAMES)]

    assert configs
    assert {config.model.model_type for config in configs} <= {
        _model.ModelType.PI0,
        _model.ModelType.PI05,
    }
    assert "pi0_franka_short" in {config.name for config in configs}
    assert "pi05_franka_short" in {config.name for config in configs}
    assert all(config.policy_metadata["robot"] == "franka" for config in configs)


def test_franka_configs_have_no_machine_specific_asset_directory():
    configs = [_config.get_config(name) for name in (*_FRANKA_CONFIG_NAMES, *_RTC_FRANKA_CONFIG_NAMES)]
    asset_dirs = [config.data.assets.assets_dir for config in configs if config.data.assets.assets_dir is not None]
    assert all(not pathlib.PurePath(path).is_absolute() for path in asset_dirs)


def test_standard_and_rtc_configs_are_registered_from_separate_modules():
    assert tuple(config.name for config in franka_config.get_franka_configs()) == _FRANKA_CONFIG_NAMES
    assert tuple(config.name for config in rtc_franka_config.get_rtc_franka_configs()) == _RTC_FRANKA_CONFIG_NAMES


@pytest.mark.parametrize("name", _REMOVED_CONFIG_NAMES)
def test_removed_franka_configs_are_not_registered(name):
    with pytest.raises(ValueError, match="not found"):
        _config.get_config(name)


def test_rtc_configs_align_training_and_server_metadata():
    for name in _RTC_FRANKA_CONFIG_NAMES:
        config = _config.get_config(name)

        assert len(config.data.additional_input_transforms) == 1
        prefix_transform = config.data.additional_input_transforms[0]
        assert isinstance(prefix_transform, rtc_transforms.SampleActionPrefix)
        assert prefix_transform.max_delay_steps == 8
        assert config.policy_metadata["rtc"] == {
            "protocol_version": 1,
            "mode": "training_time_action_conditioning",
            "max_delay_steps": 8,
        }
        assert config.policy_metadata["action_horizon"] == config.model.action_horizon
        assert config.policy_metadata["action_dim"] == 8
