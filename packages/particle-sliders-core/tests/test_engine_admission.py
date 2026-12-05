"""Release/build identities as provenance and preserved auto-dispatch domain boundaries."""
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path

import pytest
import torch
from particle_sliders import engine
from test_conditional_engine import fixture, equal


@pytest.mark.parametrize('width', [170, 2048, 4096, 1398528])
def test_native_wide_vectors_remain_refused(width):
    with pytest.raises(ValueError, match='width >=170'):
        engine.validate_engine_domain((1, width), response_domain='continuous_vector')
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('profile,domain', [('release-0.11.0', 'auto'),
    ('release', 'auto'), ('alz-continuous-v1', 'continuous'), ('release-unverified', 'continuous')])
def test_old_or_unqualified_profiles_are_recorded_not_refused(profile, domain):
    result = engine.validate_engine_domain((1, 32), response_domain='continuous_vector',
        pg_source_profile=profile, penalty_input_domain=domain)
    assert result['pg_source_profile'] == profile
    assert result['penalty_input_domain'] == domain
    assert result['resolved_penalty_domain'] == 'continuous'


@pytest.mark.parametrize('key,value', [('pg_version', '0.11.0'),
    ('pg_source_profile', 'release-0.11.0'), ('pg_sources_sha256', 'old-source-map')])
def test_previous_release_checkpoint_identity_refuses_transactionally(key, value):
    game = fixture()
    game.step()
    before = game.state_dict()
    wrong = deepcopy(before)
    wrong['config'][key] = value
    with pytest.raises(ValueError, match='mismatch') as refused:
        game.load_state_dict(wrong)
    assert 'original pinned particle-sliders-core/ParticleGAN source environment' in str(refused.value)
    assert 'fresh cohort' in str(refused.value)
    equal(before, game.state_dict())








def test_previous_host_source_refusal_explains_original_cohort_without_mutation():
    game = fixture()
    game.step()
    before = game.state_dict()
    wrong = deepcopy(before)
    wrong['config']['implementation_sources']['particle_sliders.engine'] = 'previous-core-source'
    with pytest.raises(ValueError, match='original pinned source/model/data cohort'):
        game.load_state_dict(wrong)
    equal(before, game.state_dict())
