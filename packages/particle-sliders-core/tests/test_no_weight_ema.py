"""Raw-only admission before allocation, without native models or GPU work."""
from copy import deepcopy

import pytest
import torch

from particle_sliders.lifecycle import CheckpointError, EMA, SessionConfig, advance
from particle_sliders.weight_policy import require_raw_provenance
from test_image_lifecycle import equal, seal, session


@pytest.mark.parametrize('decay', [0., .9, .995, True, '0.9'])
def test_config_refuses_every_non_none_weight_ema(decay):
    with pytest.raises(ValueError, match='Weight EMA is disabled'):
        SessionConfig('unused', 'raw-cohort', ema_decay=decay)
    with pytest.raises(ValueError, match='Weight EMA is disabled'):
        SessionConfig('unused', 'raw-cohort', ema=decay)
    assert SessionConfig('unused', 'raw-cohort').options['ema_decay'] is None


def test_ema_compatibility_class_never_allocates_a_shadow():
    class NoState:
        def state_dict(self):
            pytest.fail('shadow allocation')
    assert EMA(NoState()).state_dict() == {'decay': None, 'values': None}
    with pytest.raises(ValueError, match='Weight EMA is disabled'):
        EMA(NoState(), .995)


def test_averaging_object_refused_before_optimizer_update():
    active = session()
    before = active.checkpoint()
    with pytest.raises(ValueError, match='EMA'):
        advance(active.game, ema=object())
    equal(before, active.checkpoint())


def test_ema_artifacts_rejected_before_any_inference_backend_preparation():
    active = session()
    packet = active.export()
    packet['payload']['selection'] = 'ema'
    seal(packet)
    before = active.checkpoint()
    with pytest.raises(CheckpointError, match='raw'):
        active.load_inference(packet)
    equal(before, active.checkpoint())
    with pytest.raises(ValueError, match='raw'):
        active.export_inference(selection='ema', specification=None)


@pytest.mark.parametrize('metadata', [
    {'weights_kind': 'ema'}, {'effective_ema': {'decay': .9}}, {'ema': .995}, {'ema_decay': .9},
])
def test_known_averaged_provenance_is_not_relabelled(metadata):
    original = deepcopy(metadata)
    with pytest.raises(ValueError, match='averaged|Averaged|EMA'):
        require_raw_provenance(metadata)
    assert metadata == original


def test_explicit_historical_live_export_keeps_its_raw_provenance():
    metadata = {'weights_kind': 'live', 'ema': .995}
    require_raw_provenance(metadata)
    assert metadata == {'weights_kind': 'live', 'ema': .995}
    assert not torch.cuda.is_initialized()


def test_live_recipes_are_raw_and_named_historical_stamp_is_retained():
    from particle_sliders.formulation import particle_gmix_1600_v2, winning_formulation
    from particle_sliders.recipe import SliderRecipe
    assert winning_formulation().spec['ema'] is None
    # The crowned joint winner is also a raw (no-EMA) record; the named
    # historical gmix stamp below is retained unchanged.
    assert winning_formulation().formulation_id == 'particle-joint-1600-v1'
    assert particle_gmix_1600_v2().parameters['ema'] == .995
    assert SliderRecipe().ema is None
    with pytest.raises(ValueError, match='EMA'):
        SliderRecipe.from_dict({'ema': .995})




def test_upstream_disabled_recipe_value_stays_zero_and_scalar_history_is_untouched():
    from particle_sliders.formulation import particlegan_get_recipe
    assert particlegan_get_recipe(ema_decay=0.0).ema_decay == 0.0
    with pytest.raises(ValueError, match='EMA'):
        particlegan_get_recipe(ema_decay=.9)
    require_raw_provenance({'ema_decay': 0.0})


def test_historical_stamp_cannot_be_used_to_enable_new_averaging():
    from particle_sliders.formulation import WinningFormulation, particle_gmix_1600_v2
    from particle_sliders.formulation_game import FormulationGame
    historical = WinningFormulation(particle_gmix_1600_v2())
    with pytest.raises(ValueError, match='EMA'):
        FormulationGame(historical, historical.as_dict())


@pytest.mark.parametrize('provenance_source', ['sidecar', 'embedded'])
def test_generic_checkpoint_rejects_averaged_artifact_provenance(tmp_path, provenance_source):
    import json
    from safetensors.torch import save_file
    from particle_sliders.weight_policy import require_raw_checkpoint
    path = tmp_path / 'ordinary.safetensors'
    record = {'effective_ema': {'decay': .995}}
    metadata = {'conceptmod': json.dumps(record)} if provenance_source == 'embedded' else None
    save_file({'weight': torch.ones(1)}, path, metadata=metadata)
    if provenance_source == 'sidecar':
        path.with_suffix('.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='Averaged adapter'):
        require_raw_checkpoint(path)
    if provenance_source == 'sidecar':
        assert json.loads(path.with_suffix('.json').read_text()) == record
    assert path.exists()


@pytest.mark.parametrize('call_style', ['positional', 'keyword'])
@pytest.mark.parametrize('provenance_source', ['sidecar', 'embedded'])
def test_raw_admission_precedes_host_inspection_and_preserves_wrapped_signature(tmp_path, call_style, provenance_source):
    from functools import wraps
    from inspect import signature
    import json
    from safetensors.torch import save_file
    from particle_sliders.weight_policy import raw_checkpoint_admission
    path = tmp_path / 'adapter.safetensors'
    events = []

    def inspect_host(loader):
        @wraps(loader)
        def inspected(cls, model, path):
            events.append('host snapshot')
            return loader(cls, model, path)
        return inspected

    class Loader:
        @classmethod
        @raw_checkpoint_admission
        @inspect_host
        def load(cls, model, path):
            events.append('loader')
            return model, path

    assert tuple(signature(Loader.load).parameters) == ('model', 'path')
    record = {'weights_kind': 'ema'}
    metadata = {'conceptmod': json.dumps(record)} if provenance_source == 'embedded' else None
    save_file({'weight': torch.ones(1)}, path, metadata=metadata)
    if provenance_source == 'sidecar':
        path.with_suffix('.json').write_text(json.dumps(record))
    with pytest.raises(ValueError, match='Averaged adapter'):
        if call_style == 'keyword':
            Loader.load(model=None, path=path)
        else:
            Loader.load(None, path)
    assert events == []

    if provenance_source == 'sidecar':
        path.with_suffix('.json').write_text(json.dumps({'weights_kind': 'raw'}))
    save_file({'weight': torch.ones(1)}, path, metadata={'conceptmod': json.dumps({'weights_kind': 'raw'})})
    assert Loader.load(None, path) == (None, path)
    assert events == ['host snapshot', 'loader']


DISABLED_STRINGS = [{'ema_decay': 'None'}, {'ema_decay': '0.0'}, {'ema': '0'}, {'ema': ' NULL '}, {'ema_decay': ''},
                    {'ema': 'false'}, {'effective_ema': 'False'}, {'effective_ema': '0'},
                    {'weights_kind': 'raw', 'effective_ema': 'False'}, {'weights_kind': 'raw', 'ema_decay': 'none'}]
ENABLED_STRINGS = [{'ema_decay': '0.999'}, {'ema': 'true'}, {'ema': '{"decay": 0.995}'}, {'ema_decay': 'nan'},
                   {'ema': 'unknown'}, {'effective_ema': 'True'}, {'effective_ema': '{"decay": 0.995}'},
                   {'effective_ema': '0.9'}, {'weights_kind': ' EMA '}, {'weights_kind': 'Averaged'},
                   {'weights_kind': 'ema', 'ema_decay': 'None'}, {'weights_kind': 'raw', 'effective_ema': 'yes'}]


def _string_checkpoint(path, metadata):
    from safetensors.torch import save_file
    save_file({'weight': torch.ones(1)}, path, metadata=metadata)
    return path


@pytest.mark.parametrize('metadata', DISABLED_STRINGS)
def test_string_encoded_absent_false_or_zero_matches_typed_values(tmp_path, metadata):
    from particle_sliders.weight_policy import require_raw_checkpoint
    require_raw_provenance(dict(metadata))
    require_raw_checkpoint(_string_checkpoint(tmp_path / 'raw.safetensors', metadata))


@pytest.mark.parametrize('metadata', ENABLED_STRINGS)
def test_string_encoded_averaging_stays_fail_closed(tmp_path, metadata):
    from particle_sliders.weight_policy import require_raw_checkpoint
    with pytest.raises(ValueError, match='averaged|Averaged|EMA'):
        require_raw_provenance(dict(metadata))
    with pytest.raises(ValueError, match='averaged|Averaged|EMA'):
        require_raw_checkpoint(_string_checkpoint(tmp_path / 'averaged.safetensors', metadata))
