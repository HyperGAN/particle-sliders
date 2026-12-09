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
    assert PG_VERSION == '0.17.0'
    assert PG_SOURCE_PROFILE == 'release-0.17.0'
    assert particle_sliders.ConditionalParticleGAN is ConditionalParticleGAN
    # The manifest still records the reviewed reference release, and
    # _released_sources() truthfully hashes the *installed* sources as
    # provenance, whatever release they belong to.
    document = json.loads(Path(engine.__file__).with_name('engine_release.json').read_text())
    assert document['version'] == PG_VERSION
    assert document['source_profile'] == PG_SOURCE_PROFILE
    assert document['source_tag'] == f'v{PG_VERSION}'
    assert document['source_commit'] == engine.PG_SOURCE_COMMIT
    assert document['wheel_sha256'] == engine.PG_WHEEL_SHA256
    root = Path(particlegan.__file__).resolve().parent
    installed = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(root.rglob('*.py'))}
    assert engine._released_sources() == engine._hash(installed)
    if metadata.version('particlegan') == PG_VERSION:
        assert installed == document['python_sources']
    assert engine_options({'pg_version': '0.17.0'}) == dict(pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain='auto')


def test_default_game_resolves_upstream_recipe_without_hidden_decay_or_ema(monkeypatch):
    from particle_sliders.lifecycle import EMA
    from particle_sliders.optimizer_policy import configure_dense_profile

    calls = []
    original = engine.get_recipe

    def resolve(name, **options):
        calls.append((name, options))
        return original(name, **options)

    monkeypatch.setattr(engine, 'get_recipe', resolve)
    game = fixture()
    assert len(calls) == 1 and calls[0][0] == 'bispf_optimized'
    name, options = calls[0]
    resolved, _ = configure_dense_profile(original(name, **options))
    assert asdict(game.recipe) == asdict(resolved)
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


def test_game_signature_records_installed_release(monkeypatch):
    original = engine.version
    monkeypatch.setattr(engine, 'version', lambda name: '0.17.1' if name == 'particlegan' else original(name))
    assert fixture().signature['pg_version'] == '0.17.1'


@pytest.mark.parametrize('options', [
    dict(pg_version='0.11.0'), dict(pg_source_profile='release-0.11.0'),
    dict(pg_version='0.11.2'), dict(pg_source_profile='release'),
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


@pytest.mark.parametrize('installed', ['0.11.0', '0.11.2'])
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
    for key, wrong in [('pg_version', '0.11.0'), ('pg_source_profile', 'release'), ('pg_sources_sha256', 'other')]:
        packet = deepcopy(before)
        packet['config'][key] = wrong
        with pytest.raises(ValueError, match='mismatch'):
            game.load_state_dict(packet)
        equal(before, game.state_dict())
    assert not torch.cuda.is_initialized()
