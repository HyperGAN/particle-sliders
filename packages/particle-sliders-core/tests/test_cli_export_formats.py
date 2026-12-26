"""Explicit artifact selection; authored pending an admitted CPU slot."""
from dataclasses import replace
import json

import pytest
import torch

from particle_sliders import lifecycle
from particle_sliders.inference import INFERENCE_V2
from particle_sliders.lifecycle import SessionConfig, UnsupportedOperation
from particle_sliders.session_cli import main
from test_compact_inference import plugin  # shared local staged fixture
from test_execution_session_worker import lora_plugin


@pytest.mark.parametrize('format,names', [
    ('v1', {'adapter.pt'}), ('v2', {'adapter-v2.pt'}), ('both', {'adapter.pt', 'adapter-v2.pt'}),
])
def test_explicit_cli_formats(tmp_path, lora_plugin, format, names):
    config = SessionConfig('compact-fixture', 'cli-new-source-cohort',
        model_file=str(tmp_path / 'model.pt'), training_file=str(tmp_path / 'training.pt'), ema_decay=None)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.as_dict()))
    output = tmp_path / 'run'
    main(['train', '--config', str(path), '--out', str(output), '--stop-after', '2',
          '--export-format', format, '--selection', 'raw'])
    assert {p.name for p in output.glob('adapter*.pt')} == names
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['export']['policy'] == 'paired-up-v2'
    assert manifest['export']['training_sha256'] == manifest['files']['training.pt']
    assert set(manifest['files']) == names | {name + '.export-v2.json' for name in names} | {
        'training.pt', 'checkpoint.json', 'metrics.jsonl'}
    if format != 'v1':
        artifact = torch.load(output / 'adapter-v2.pt', weights_only=True)
        assert artifact['schema'] == INFERENCE_V2 and artifact['selection'] == 'raw'


def test_owned_legacy_factory_can_retry_completed_delivery(tmp_path, lora_plugin, monkeypatch):
    class Owned:
        def open_training(self, config, *, resume):
            calls.append(resume)
            session = lora_plugin.TRAINING.open(config, operation='resume' if resume else 'train')
            if resume is not None:
                session.restore(lifecycle.read_packet(resume))
            return session
    calls = []
    monkeypatch.setattr(lifecycle, 'backend', lambda name: Owned())
    config = SessionConfig('compact-fixture', 'cli-retry', model_file=str(tmp_path / 'model.pt'),
                           training_file=str(tmp_path / 'training.pt'), ema_decay=None)
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.as_dict()))
    first, second = tmp_path / 'first', tmp_path / 'second'
    args = ['train', '--config', str(path)]
    main([*args, '--out', str(first)])
    main([*args, '--out', str(second), '--resume', str(first / 'training.pt')])
    assert calls == [None, first / 'training.pt']
    assert (second / 'metrics.jsonl').read_text() == ''
    assert json.loads((second / 'manifest.json').read_text())['export']['policy'] == 'paired-up-v2'
    assert torch.load(first / 'adapter.pt', weights_only=True)['sha256'] == (
        torch.load(second / 'adapter.pt', weights_only=True)['sha256'])


def test_missing_v2_spec_fails_before_update_or_output(tmp_path, plugin, monkeypatch):
    prepare = plugin.TRAINING.prepare
    def without_spec(options):
        binding = prepare(options)
        binding.inference = None
        binding.game.step = lambda: pytest.fail('update before v2 specification admission')
        return binding
    product = replace(plugin.TRAINING, prepare=without_spec)
    monkeypatch.setattr(lifecycle, 'backend', lambda name: product)
    config = SessionConfig('compact-fixture', 'cli-new-source-cohort',
        model_file=str(tmp_path / 'model.pt'), training_file=str(tmp_path / 'training.pt'))
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(config.as_dict()))
    output = tmp_path / 'run'
    with pytest.raises(UnsupportedOperation, match='InferenceSpec'):
        main(['train', '--config', str(path), '--out', str(output), '--export-format', 'v2'])
    assert not output.exists()
