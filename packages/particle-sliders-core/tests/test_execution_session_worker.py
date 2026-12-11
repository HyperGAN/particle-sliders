"""Exercise the worker through an installed product's public session API."""
import json

import pytest
import torch

from particle_sliders import lifecycle
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.execution.session_worker import main
from test_compact_inference import plugin


@pytest.fixture
def worker(tmp_path, plugin, monkeypatch):
    monkeypatch.setattr(lifecycle, 'backend', lambda name: plugin.TRAINING)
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
