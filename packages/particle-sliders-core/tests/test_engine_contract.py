"""Release/profile provenance (not admission) and same-version identity boundaries."""
from copy import deepcopy
from dataclasses import asdict
import importlib.metadata as metadata

import pytest
import torch

from particle_sliders.lifecycle import Backend, BackendUnavailable, Capabilities, SessionConfig
from particle_sliders import engine
from particle_sliders.engine import (ConditionalParticleGAN, PG_SOURCE_PROFILE, PG_VERSION,
                                     engine_options)
from test_conditional_engine import fixture, equal


def test_explicit_release_manifest_and_public_export():
    import hashlib
    import json
    from pathlib import Path
    import particlegan
    import particle_sliders
    from particle_sliders import anima_v2
    assert PG_VERSION == '0.20.1'
    assert PG_SOURCE_PROFILE == 'release-0.20.1'
    assert (anima_v2.PG_VERSION, anima_v2.PG_SOURCE_PROFILE) == (PG_VERSION, PG_SOURCE_PROFILE)
    assert particle_sliders.ConditionalParticleGAN is ConditionalParticleGAN
    # The manifest still records the reviewed reference release, and
    # _released_sources() truthfully hashes the *installed* sources as
    # provenance, whatever release they belong to.
    document = json.loads(Path(engine.__file__).with_name('engine_release.json').read_text())
    assert document['version'] == PG_VERSION
    assert document['source_profile'] == PG_SOURCE_PROFILE
    root = Path(particlegan.__file__).resolve().parent
    installed = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob('*.py'))}
    assert engine._released_sources() == engine._hash(installed)
    if metadata.version('particlegan') == PG_VERSION:
        assert document['python_sources'] == installed
    assert engine_options({'pg_version': '0.20.1'}) == dict(pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain='auto')


def test_default_game_resolves_upstream_recipe_without_hidden_decay_or_ema(monkeypatch):
    from particle_sliders.lifecycle import EMA

    calls = []
    original = engine.get_recipe

    def resolve(name, **options):
        calls.append((name, options))
        return original(name, **options)

    monkeypatch.setattr(engine, 'get_recipe', resolve)
    game = fixture(use_default=True)
    assert len(calls) == 1 and calls[0][0] == engine.DEFAULT_PRESET == 'unified_v22'
    name, options = calls[0]
    assert options['ema_decay'] == 0.0
    assert asdict(game.recipe) == asdict(original(name, **options))
    assert game.recipe.ema_decay == 0
    assert EMA(game.network).values is None
    rates = [[group['lr'] for group in optimizer.param_groups]
             for optimizer in (game.opt_g, game.opt_d)]
    # Inspect the scheduler at all historical phase boundaries. These are
    # schedule queries, not optimizer updates or fabricated training steps.
    for step in (0, 199, 200, 799, 800, 959, 960, 1024, 1600):
        engine.scale_learning_rates(step, game.recipe, (game.opt_g, game.opt_d),
                                 game.base_lrs, game.prior)
        assert [[group['lr'] for group in optimizer.param_groups]
                for optimizer in (game.opt_g, game.opt_d)] == rates
    assert game.completed_steps == 0 and not torch.cuda.is_initialized()


@pytest.mark.parametrize('options', [
    dict(pg_version='0.11.0'), dict(pg_source_profile='release-0.11.0'),
    dict(pg_version='0.11.2'), dict(pg_source_profile='release'),
    dict(pg_version='0.12.0'), dict(pg_source_profile='release-0.12.0'),
    dict(pg_source_profile='alz-continuous-v1'),
])
def test_any_version_or_overlay_reaches_factory(options):
    # Declared versions/profiles are provenance, not an admission gate: the
    # open proceeds all the way to the product factory for every one of them.
    calls = []
    def factory(options):
        calls.append('allocate')
        raise RuntimeError('factory sentinel')
    contract = Backend('cpu', Capabilities('adapter_gan', False), factory, lambda options: None)
    with pytest.raises(RuntimeError, match='factory sentinel'):
        contract.open(SessionConfig('cpu', 'new093', **options))
    assert calls == ['allocate']
    assert engine_options(options) == dict(
        pg_source_profile=options.get('pg_source_profile', PG_SOURCE_PROFILE),
        penalty_input_domain='auto')


@pytest.mark.parametrize('installed', ['0.11.0', '0.11.2', '0.12.0'])
def test_installed_version_is_not_an_admission_gate(monkeypatch, installed):
    original = metadata.version
    monkeypatch.setattr(metadata, 'version', lambda name: installed if name == 'particlegan' else original(name))
    calls = []
    def factory(options):
        calls.append('allocate')
        raise RuntimeError('factory sentinel')
    contract = Backend('cpu', Capabilities('adapter_gan', False), factory, lambda options: None)
    with pytest.raises(RuntimeError, match='factory sentinel'):
        contract.open(SessionConfig('cpu', 'new093'))
    assert calls == ['allocate']


def test_old_version_and_source_receipts_cannot_rebind():
    game = fixture()
    game.step()
    before = game.state_dict()
    for key, wrong in [('pg_version', '0.17.0'), ('pg_source_profile', 'release-0.17.0'),
                       ('pg_sources_sha256', 'other')]:
        packet = deepcopy(before)
        packet['config'][key] = wrong
        with pytest.raises(ValueError, match='mismatch'):
            game.load_state_dict(packet)
        equal(before, game.state_dict())
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('particles', [False, True])
def test_v22_executes_the_release_components_and_protected_backward(monkeypatch, particles):
    import particlegan as pg

    game = fixture(use_default=True, particles=particles)
    bank = dict(num_particles=8, z_dim=2) if particles else {}
    assert game.recipe == pg.get_recipe(batch_size=4, total_steps=5, ema_decay=0., **bank)
    assert game.recipe.optimizer_family == 'unified_v22_equil'
    assert game.recipe.rhbi_self_coupling == 'feydy_atomic_v22'
    assert isinstance(game.loss, pg.UnifiedV22GANLoss)
    assert isinstance(game.penalty, pg.UnifiedV22CriticPenalty)
    assert isinstance(game.opt_g, pg.UnifiedV22Optimizer)
    assert isinstance(game.opt_d, pg.UnifiedV22Optimizer)
    if particles:
        assert isinstance(game.spread, pg.UnifiedV22PriorRegularizer)
    calls = []
    backward = game.opt_g.backward_with_protected

    def observe(adversarial, auxiliary):
        calls.append((adversarial.detach().item(), None if auxiliary is None else auxiliary.detach().item()))
        return backward(adversarial, auxiliary)

    monkeypatch.setattr(game.opt_g, 'backward_with_protected', observe)
    phase = game.opt_d.record.etc_phase
    result = game.step()
    assert game.opt_d.record.etc_phase != phase
    assert calls == [(result['g_adv'], result['prior_regularization'] if particles else None)]
    assert 'unified_v22_ell' in result
    assert game.signature['recipe']['critic_formulation'] == 'unified_v22'


def test_v22_clears_transient_critic_state_after_interruption(monkeypatch):
    game = fixture(use_default=True)
    record = game.opt_d.record
    clear = record.clear_step_etc
    calls = []

    def observe():
        calls.append('clear')
        clear()

    def fail(real, fake):
        calls.append('loss')
        raise InterruptedError

    monkeypatch.setattr(record, 'clear_step_etc', observe)
    monkeypatch.setattr(game.loss, 'd_loss', fail)
    with pytest.raises(InterruptedError):
        game.step()
    assert calls[-2:] == ['loss', 'clear']
    assert game.completed_steps == 0


@pytest.mark.parametrize('preset,family,loss_name,opt_name,ell_key', [
    ('unified_v21', 'unified_v21_equil', 'UnifiedV21GANLoss', 'UnifiedV21Optimizer', 'unified_v21_ell'),
    ('unified_v20', 'unified_v20_equil', 'UnifiedV20GANLoss', 'UnifiedV20Optimizer', 'unified_v20_ell'),
])
def test_v21_and_v20_remain_runnable_under_upstream_settlement(monkeypatch, preset, family, loss_name, opt_name, ell_key):
    import particlegan as pg

    base = fixture(use_default=True)
    game = ConditionalParticleGAN(
        base.backend, base.rows, base.critic, conditions=base.conditions,
        particles=base.network.particles, batch_size=4, total_steps=5,
        preset=preset, boundary_mode='upstream_settlement',
    )
    assert game.recipe.optimizer_family == family
    assert isinstance(game.loss, getattr(pg, loss_name))
    assert isinstance(game.opt_g, getattr(pg, opt_name))
    calls = []
    backward = game.opt_g.backward_with_protected

    def observe(adversarial, auxiliary):
        calls.append((adversarial.detach().item(), None if auxiliary is None else auxiliary.detach().item()))
        return backward(adversarial, auxiliary)

    monkeypatch.setattr(game.opt_g, 'backward_with_protected', observe)
    phase = game.opt_d.record.etc_phase
    result = game.step()
    assert game.opt_d.record.etc_phase != phase
    assert calls == [(result['g_adv'], result['prior_regularization'])]
    assert ell_key in result
