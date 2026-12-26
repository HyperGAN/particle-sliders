"""Exercise the worker through an installed product's public session API."""
from contextlib import contextmanager
import hashlib
import json
import sys

import pytest
import torch

from particle_sliders import lifecycle
from particle_sliders.backends import AdapterParameters
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.native_lora import LoRANetwork
from particle_sliders.execution.session_worker import main
from test_compact_inference import plugin


@pytest.fixture
def lora_plugin(plugin, monkeypatch):
    """Real Conv2d LoRA in a native session, including its flattened training owner."""
    class NativeLoRA(plugin.Native):
        def __init__(self, model_file):
            super().__init__(model_file)
            self.adapter = LoRANetwork(self.model, rank=2, alpha=2, target_plan=[('edit', self.model)])
            self.network = AdapterParameters(self.adapter.named_parameters(), self.scaled)

        @contextmanager
        def scaled(self, scale):
            previous = self.adapter.edit.multiplier
            try:
                self.adapter.edit.multiplier = scale
                yield
            finally:
                self.adapter.edit.multiplier = previous

        def _velocity(self, condition, latent, timestep):
            return self.model(latent) + condition

    monkeypatch.setattr(plugin, 'Native', NativeLoRA)
    monkeypatch.setattr(lifecycle, 'backend', lambda name: plugin.TRAINING)
    return plugin


@pytest.fixture
def worker(tmp_path, lora_plugin):
    config = SessionConfig('compact-fixture', 'periodic-new-source-cohort', steps=4,
                           model_file=str(tmp_path / 'model.pt'),
                           training_file=str(tmp_path / 'training.pt'), ema_decay=None)
    configfile = tmp_path / 'config.json'
    configfile.write_text(json.dumps(config.as_dict()))

    def run(name, *args):
        output = tmp_path / name
        main(['--config', str(configfile), '--output', str(output),
              '--checkpoint-every', '1', *map(str, args)])
        return output

    return run


def check_terminal(run, status, steps):
    progress = json.loads((run / 'progress.json').read_text())
    result = json.loads((run / 'result.json').read_text())
    assert progress['status'] == result['status'] == status
    assert progress['completed_steps'] == result['completed_steps'] == steps
    assert progress['checkpoint'] == result['checkpoint']
    assert result['rendered_images'] == 0 and result['lr_search'] is False


def test_periodic_session_and_exact_resume(worker):
    first = worker('first', '--stop-after', 2)
    assert len(list((first / 'checkpoints').iterdir())) == 2
    check_terminal(first, 'checkpointed', 2)
    resumed = worker('resumed', '--resume', first / 'checkpoints/step-000002')
    uninterrupted = worker('full')
    checkpoint = 'checkpoints/step-000004/training.pt'
    saved = torch.load(uninterrupted / checkpoint, weights_only=True)
    assert torch.load(resumed / checkpoint, weights_only=True)['sha256'] == saved['sha256']
    check_terminal(resumed, 'completed', 4)

    exported = worker('exported', '--resume', resumed / checkpoint)
    assert not (exported / 'metrics.jsonl').exists()
    assert torch.load(exported / checkpoint, weights_only=True)['sha256'] == saved['sha256']
    check_terminal(exported, 'completed', 4)
    for run in (first, resumed, uninterrupted, exported):
        assert json.loads((run / 'result.json').read_text())['export_policy'] == 'paired-up-v2'
    assert torch.load(resumed / 'adapter.pt', weights_only=True)['sha256'] == (
        torch.load(uninterrupted / 'adapter.pt', weights_only=True)['sha256'])


def test_partial_delivery_fits_once_binds_both_files_and_leaves_full_raw(worker, monkeypatch):
    from particle_sliders.export_v2 import verify_receipt
    from particle_sliders.isolation import PairedUpCalibrator

    calls = []
    fit = PairedUpCalibrator.fit
    def measured(self, *args, **kwargs):
        calls.append(len(self.sites))
        return fit(self, *args, **kwargs)
    monkeypatch.setattr(PairedUpCalibrator, 'fit', measured)
    run = worker('paired', '--stop-after', 2, '--export-format', 'both')
    assert calls == [1]
    full = run / 'checkpoints/step-000002/training.pt'
    manifest = json.loads((run / 'manifest.json').read_text())
    receipt = manifest['export']
    assert receipt['policy'] == 'paired-up-v2' and receipt['status'] == 'calibrated'
    assert receipt['training_sha256'] == hashlib.sha256(full.read_bytes()).hexdigest()
    for path in (run / 'adapter.pt', run / 'adapter-v2.pt'):
        sidecar = verify_receipt(path)
        assert sidecar['report'] == receipt['report']
        assert sidecar['sha256'] == manifest['files'][path.name]
    legacy = torch.load(run / 'adapter.pt', weights_only=True)['payload']['adapter']['network']
    native = torch.load(run / 'adapter-v2.pt', weights_only=True)['network']
    assert all(torch.equal(value, legacy[key]) for key, value in native.items())
    raw = worker('raw', '--resume', full, '--stop-after', 2, '--export-policy', 'raw')
    assert calls == [1]
    assert json.loads((raw / 'manifest.json').read_text())['export']['status'] == 'raw'
    assert not list(raw.glob('*.export-v2.json'))
    weights = torch.load(raw / 'adapter.pt', weights_only=True)['payload']['adapter']['network']
    assert torch.equal(weights['weights.0'], native['weights.0'])
    assert not torch.equal(weights['weights.1'], native['weights.1'])


def test_archived_raw_resume_and_marker_validation(worker, tmp_path):
    raw = worker('raw', '--export-policy', 'raw', '--stop-after', 1)
    directory = raw / 'checkpoints/step-000001'
    marked = worker('marked', '--resume', directory, '--stop-after', 2)
    assert json.loads((marked / 'result.json').read_text())['export_policy'] == 'raw'
    old = tmp_path / 'old.pt'
    old.write_bytes((directory / 'training.pt').read_bytes())
    resumed = worker('historical', '--resume', old)
    assert json.loads((resumed / 'result.json').read_text())['export_policy'] == 'raw'
    marker = directory / 'checkpoint.json'
    marker.write_text(json.dumps(dict(json.loads(marker.read_text()), sha256='wrong')))
    with pytest.raises(ValueError, match='checkpoint SHA256'):
        worker('invalid', '--resume', directory)
    assert not (tmp_path / 'invalid').exists()


def test_old_install_keeps_raw_and_rejects_explicit_calibration(worker, monkeypatch, tmp_path, capsys):
    monkeypatch.setitem(sys.modules, 'particle_sliders.export_v2', None)
    output = worker('old', '--stop-after', 1)
    assert 'predates paired-up-v2' in capsys.readouterr().err
    assert json.loads((output / 'result.json').read_text())['export_policy'] == 'raw'
    with pytest.raises(RuntimeError, match='installed product core'):
        worker('unsupported', '--export-policy', 'paired-up-v2')
    assert not (tmp_path / 'unsupported').exists()


def test_product_native_paths_bind_each_checkpoint_and_clear_stale_proof(lora_plugin, tmp_path):
    from particle_sliders.execution.session_worker import deliver_native, export_policy, receipt_path, save_checkpoint
    from particle_sliders.export_v2 import verify_receipt
    cfg = SessionConfig('compact-fixture', 'native-product', steps=4, ema_decay=None,
                        model_file=str(tmp_path / 'model.pt'), training_file=str(tmp_path / 'training.pt'))
    first, second = tmp_path / 'FULL1.pt', tmp_path / 'FULL2.pt'
    raw = tmp_path / 'export/RAW.pt'
    with lora_plugin.TRAINING.open(cfg) as session:
        session.train(stop_after=1)
        save_checkpoint(session, first, 'paired-up-v2')
        deliver_native(session, raw, checkpoint=first, policy='paired-up-v2')
        assert verify_receipt(raw)['training_sha256'] == hashlib.sha256(first.read_bytes()).hexdigest()
        session.train(stop_after=2)
        save_checkpoint(session, second, 'raw')
        deliver_native(session, raw, checkpoint=second, policy='raw')
        assert not receipt_path(raw).exists()
        assert export_policy(None, first) == 'paired-up-v2'
        assert export_policy(None, second) == 'raw'
        with pytest.raises(ValueError, match='paths must differ'):
            deliver_native(session, second, checkpoint=second, policy='raw')


def test_second_writer_failure_publishes_neither_format_and_keeps_full(worker, monkeypatch, tmp_path):
    def fail(self, path, *, selection):
        raise RuntimeError('cannot serialize native packet')

    monkeypatch.setattr(lifecycle.SliderSession, 'export_inference', fail)
    with pytest.raises(RuntimeError, match='cannot serialize'):
        worker('partial', '--export-format', 'both')
    output = tmp_path / 'partial'
    assert (output / 'checkpoints/step-000004/training.pt').exists()
    assert not list(output.glob('adapter*'))
    assert not (output / 'manifest.json').exists() and not (output / 'result.json').exists()


@pytest.mark.parametrize('target', [0, 5])
def test_invalid_boundary_precedes_updates_including_old_train_api(worker, monkeypatch, tmp_path, target):
    def old_train(self, *, stop_after):
        pytest.fail('invalid boundary reached the legacy update loop')

    monkeypatch.setattr(lifecycle.SliderSession, 'train', old_train)
    with pytest.raises(ValueError, match='fixed budget'):
        worker('invalid', '--stop-after', target)
    assert not (tmp_path / 'invalid').exists()


def test_worker_only_reports_success_after_native_cleanup(worker, monkeypatch, tmp_path):
    def close(self):
        raise RuntimeError('native cleanup failed')

    monkeypatch.setattr(lifecycle.SliderSession, 'close', close)
    with pytest.raises(RuntimeError, match='native cleanup failed'):
        worker('cleanup')
    output = tmp_path / 'cleanup'
    assert (output / 'checkpoints/step-000004/training.pt').is_file()
    assert not (output / 'result.json').exists()
    assert json.loads((output / 'progress.json').read_text())['status'] == 'training'


def test_owned_backend_receives_full_before_construction(worker, monkeypatch, plugin):
    class OwnedContract:
        def open_training(self, config, *, resume):
            calls.append(resume)
            session = plugin.TRAINING.open(config, operation="resume" if resume else "train")
            if resume is not None:
                session.restore(lifecycle.read_packet(resume))
            return session

    calls = []
    monkeypatch.setattr(lifecycle, "backend", lambda name: OwnedContract())
    first = worker("owned-first", "--stop-after", 1)
    full = first / "checkpoints" / "step-000001" / "training.pt"
    resumed = worker("owned-resumed", "--resume", full.parent, "--stop-after", 2)
    assert calls == [None, full]
    check_terminal(resumed, "checkpointed", 2)
