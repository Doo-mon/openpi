import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import gemma
from openpi.models import pi0


def test_action_prefix_mask_supports_per_example_lengths():
    mask = pi0.make_action_prefix_mask(jnp.asarray([0, 2, 4]), 4)
    np.testing.assert_array_equal(
        mask,
        np.asarray(
            [
                [False, False, False, False],
                [True, True, False, False],
                [True, True, True, True],
            ]
        ),
    )


def test_prepare_prefill_actions_pads_horizon_and_dimension():
    actions = pi0.prepare_prefill_actions(
        jnp.ones((2, 3)),
        batch_size=1,
        action_horizon=4,
        action_dim=5,
    )
    assert actions.shape == (1, 4, 5)
    np.testing.assert_array_equal(actions[0, :2, :3], 1)
    np.testing.assert_array_equal(actions[0, 2:], 0)


def test_action_prefix_mask_rejects_non_vector_lengths():
    with pytest.raises(ValueError, match="scalar or shape"):
        pi0.make_action_prefix_mask(jnp.ones((2, 2), dtype=jnp.int32), 4)


@pytest.mark.parametrize("per_token", [False, True])
def test_adarms_accepts_chunk_or_per_token_timestep(per_token):
    inputs = jnp.ones((2, 4, 8), dtype=jnp.float32)
    condition = jnp.ones((2, 4, 8) if per_token else (2, 8), dtype=jnp.float32)
    norm = gemma.RMSNorm()
    variables = norm.init(jax.random.key(0), inputs, condition)

    outputs, gate = norm.apply(variables, inputs, condition)

    assert outputs.shape == inputs.shape
    assert gate.shape == ((2, 4, 8) if per_token else (2, 1, 8))
