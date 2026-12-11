"""Exercise released unified_v17 probe selection above 8192 values per row."""
from importlib.metadata import version

import pytest
import torch

from particle_sliders.anima_v2 import PairedFormCritic, initialize_fresh, pair_condition
from particle_sliders.anima_v2_game import AnimaV2Game
from test_anima_v2 import Backend, Row


class ShapeBackend(Backend):
    def generated(self, row):
        # Produce a differentiable native-shaped field from an actual cycle28
        # projection. This probe exercises the stock penalty and its backward.
        return row.neutral + self.network(row.row['x']).mean()


@pytest.fixture(autouse=True)
def released_profile():
    if version('particlegan') != '0.17.0':
        pytest.skip('Anima V2 uses the release 0.17.0 penalty')
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def stock_update(shape, domain, axis):
    torch.manual_seed(71)
    backend = ShapeBackend()
    critic = PairedFormCritic(shape[axis], channel_axis=axis)
    bank = backend.network.particles
    initialize_fresh(backend.network, critic, seed=71, cohort_id='large-row',
                     source_identity={'test': 'stock-penalty-shape'}, particles=bank)
    neutral = torch.randn((2, *shape[1:]))
    target = neutral + .2 * neutral.sin() + .1
    rows = [Row({'x': torch.randn(1, 4)}, t, n) for t, n in zip(target.split(1), neutral.split(1))]
    game = AnimaV2Game(backend, rows, critic, particles=bank, response_domain=domain,
                       conditions=pair_condition(target, neutral, channel_axis=axis),
                       batch_size=2, seed=7, total_steps=8,
                       recipe_overrides={'lr':.00075, 'd_lr_mult':12., 'prior_lr_mult':40.})
    metrics = game.step()
    assert game.completed_steps == 1
    assert any(branch.up.weight.detach().count_nonzero() for branch in backend.network.branches)
    assert all(torch.isfinite(torch.as_tensor(metrics[k])).all() for k in ('d_loss','g_loss'))
    return {k:metrics[k] for k in ('d_loss','g_loss')}


@pytest.mark.parametrize('shape,domain,axis', [
    ((1, 8256), 'continuous_vector', -1),
    ((1, 129, 64), 'continuous_packed', -1),
    ((1, 4, 65, 32), 'continuous_field', 1),
    ((1, 4, 2, 32, 32), 'continuous_field', 1),  # Exactly 8192, generic small-field branch.
])
def test_stock_update_at_large_native_rank(shape, domain, axis):
    stock_update(shape, domain, axis)


def test_release_probe_requires_four_axes_for_large_temporal_fields():
    with pytest.raises(ValueError, match='too many values to unpack'):
        stock_update((1, 4, 2, 33, 32), 'continuous_field', 1)
    stock_update((1, 4, 2 * 33, 32), 'continuous_field', 1)
