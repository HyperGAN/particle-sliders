from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
from particle_sliders.engine import DEFAULT_PRESET
from particle_sliders_vibe import read_json, weight_export, write_json
from particle_sliders_vibe import image_training as training


@pytest.fixture
def image_fit(tmp_path, monkeypatch, projection_game):
    # Keep the normal train/FULL/RAW path with a real CPU correction.
    updates = []
    baseline = torch.zeros(1)

    class Rows:
        count = 1
        load = Mock()

        def __getitem__(self, i):
            return projection_game.rows[i]

        def __len__(self):
            return len(projection_game.rows)

        def features(self):
            return baseline

    class Adapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.up = projection_game.network.up
            self.down = projection_game.network.down
            self.register_buffer("weight", baseline.clone())

        def export(self, path, **provenance):
            with path.open("xb") as output:
                output.write(f"{self.weight.item()} {provenance['manifest_hash']} {self.up.weight.tolist()}".encode())

    @contextmanager
    def opened_game(rows, features, initial, seed, horizon, kwargs):
        adapter = Adapter()
        if initial is not None:
            adapter.load_state_dict(initial["adapter"])

        class Game:
            recipe = SimpleNamespace(effective_critic_formulation=DEFAULT_PRESET, reg_every=1, ema_decay=0.)
            completed_steps = 0

            def evaluate(self, index):
                return rows[index].neutral

            def step(self):
                self.completed_steps += 1
                self.opt_d.record.calls += 1
                updates.append(self.completed_steps)
                adapter.weight.add_(1)
                return {}

            def state_dict(self):
                return {"cursor": self.completed_steps}

            def load_state_dict(self, state):
                self.completed_steps = state["cursor"]
                self.opt_d.record.calls = self.completed_steps

        game = Game()
        game.network, game.rows, game.backend = adapter, rows, projection_game.backend
        game.opt_d = SimpleNamespace(record=SimpleNamespace(calls=0))
        yield game, adapter, torch.nn.Identity(), {"seed": seed}

    host = SimpleNamespace(rates=(1., 1., 1.), rate_source="fixture", raw_profile="test",
                           runtime=SimpleNamespace(identity="cpu"), game=opened_game)
    run = SimpleNamespace(root=tmp_path, host=host)
    monkeypatch.setattr(training, "TrainingRows", lambda host, shards: Rows())
    monkeypatch.setattr(training, "check_checkpoint", lambda *args: None)
    monkeypatch.setattr(training, "version", lambda name: "fixture")
    monkeypatch.setattr(training, "UPDATES", 4)
    return lambda: training.train(run, [], None), updates


def test_final_image_screen_and_raw_use_correction_but_full_stays_live(tmp_path, image_fit, projection_game, monkeypatch):
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

    fit, updates = image_fit
    net = projection_game.network
    original = net.up.weight.detach().clone()
    snapshots = {}
    monkeypatch.setattr(training, "check_checkpoint",
                        lambda run, reader, step, binding: snapshots.update({step: net.up.weight.detach().clone()}))
    raw = fit()
    assert read_json(tmp_path / "fit/manifest.json")["export_policy"] == EXPORT_V2
    assert verify_receipt(raw["path"]) == read_json(tmp_path / "fit/finished.json")["export_v2"]
    assert all(torch.equal(snapshots[step], original) for step in (1, 2, 3))
    assert not torch.equal(snapshots[4], original)
    assert str(snapshots[4].tolist()) in (tmp_path / "fit/RAW4.safetensors").read_text()
    assert torch.equal(net.up.weight, original)
    assert torch.equal(torch.load(tmp_path / "fit/FULL.pt", weights_only=True)["adapter"]["up.weight"], original)
    sidecar = weight_export.sidecar(raw["path"])
    write_json(sidecar, dict(read_json(sidecar), sha256="0" * 64))
    with pytest.raises(ValueError):
        fit()
    assert updates == [1, 2, 3, 4]


def test_old_fit_manifest_finishes_without_v2(tmp_path, image_fit, monkeypatch):
    fit, _ = image_fit
    with monkeypatch.context() as patch:
        patch.setattr(training, "TrainingRows", Mock(side_effect=InterruptedError))
        with pytest.raises(InterruptedError):
            fit()
    path = tmp_path / "fit/manifest.json"
    manifest = read_json(path)
    del manifest["export_policy"]
    write_json(path, manifest)
    raw = fit()
    assert fit() == raw
    assert not weight_export.sidecar(raw["path"]).exists()
    assert "export_v2" not in read_json(tmp_path / "fit/finished.json")


@pytest.mark.parametrize("interrupted_at", ["RAW4.engine.json", "RAW4.scoped.json", "finished.json"])
def test_resume_completes_partial_export_without_more_updates(tmp_path, monkeypatch, image_fit, interrupted_at):
    fit, updates = image_fit

    def interrupt(path, value):
        if path.name == interrupted_at:
            raise InterruptedError
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(training, "write_json", interrupt)
        with pytest.raises(InterruptedError):
            fit()
    path = tmp_path / "fit/RAW4.safetensors"
    original = training.pin(path)
    inode = path.stat().st_ino
    assert fit() == fit() == original
    assert path.stat().st_ino == inode
    assert updates == [1, 2, 3, 4]
    for suffix in (".engine.json", ".scoped.json"):
        assert read_json(path.with_suffix(suffix))["sha256"] == original["sha256"]


def test_conflicting_uncommitted_weights_are_preserved(tmp_path, image_fit):
    fit, _ = image_fit
    fit()
    (tmp_path / "fit/finished.json").unlink()
    path = tmp_path / "fit/RAW4.safetensors"
    path.write_bytes(b"another adapter")
    with pytest.raises(ValueError, match="existing RAW"):
        fit()
    assert path.read_bytes() == b"another adapter"
    assert not (tmp_path / "fit/finished.json").exists()


def test_legacy_completion_can_verify_restored_full(tmp_path, image_fit):
    fit, _ = image_fit
    raw = fit()
    done = tmp_path / "fit/finished.json"
    receipt = read_json(done)
    del receipt["sidecars"]
    write_json(done, receipt)
    (tmp_path / "fit/initialization.json").unlink()
    assert fit() == raw
    (tmp_path / "fit/RAW4.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="frozen adapter changed"):
        fit()


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("suffix", [".engine.json", ".scoped.json"])
def test_finished_fit_verifies_both_sidecars(tmp_path, image_fit, legacy, suffix):
    fit, updates = image_fit
    raw = fit()
    if legacy:
        done = tmp_path / "fit/finished.json"
        receipt = read_json(done)
        del receipt["sidecars"]
        write_json(done, receipt)
    assert fit() == raw
    path = (tmp_path / "fit/RAW4.safetensors").with_suffix(suffix)
    write_json(path, {**read_json(path), "changed": True})
    with pytest.raises(ValueError, match="sidecars"):
        fit()
    path.unlink()
    with pytest.raises(FileNotFoundError):
        fit()
    assert updates == [1, 2, 3, 4]
