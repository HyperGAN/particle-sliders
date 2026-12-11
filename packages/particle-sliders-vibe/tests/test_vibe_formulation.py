"""Verify formulation dispatch at the shared image and music entry points."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from particle_sliders import anima_v2, joint2
from particle_sliders_vibe import read_json, write_json
from particle_sliders_vibe import image_training, music_cli
from particle_sliders_vibe.image_targets import TrainingRows
from particle_sliders_vibe.music_native import NativeMusicHost


@pytest.mark.parametrize("source", [joint2, anima_v2])
@pytest.mark.parametrize("old", [False, True])
def test_image_fit_dispatches_persisted_profile_and_native_pairs(tmp_path, monkeypatch, old, source):
    PROFILE, geometry = source.PROFILE, source.geometry
    data = [torch.arange(12.).reshape(1, 2, 2, 3) + i for i in range(2)]
    path = tmp_path / "teacher.pt"
    torch.save(dict(rows=[dict(n=v, features=torch.tensor([i])) for i, v in enumerate(data)],
                    plain=None, treated=None), path)
    shards = [dict(count=2, response_shape=list(data[0].shape), shard=dict(sha256="pinned", path=str(path)))]
    def row(item, plain, treated):
        return SimpleNamespace(target=item["n"] + 10, neutral=item["n"])

    @contextmanager
    def enter(rows, conditions, initial, seed, horizon, opts, *, formulation):
        assert isinstance(rows, TrainingRows)
        if old:
            assert formulation is None
            assert conditions.tolist() == [[0], [1]]
            assert opts == dict(lr=.5, d_lr_mult=3., prior_lr_mult=5.)
        else:
            assert formulation == PROFILE and conditions is None
            assert opts == dict(lr=1., d_lr_mult=2., prior_lr_mult=3.)
            pairs = rows.conditions(torch.tensor([1, 0, 1]))
            target, neutral = pairs.chunk(2, dim=1)
            torch.testing.assert_close(neutral, torch.cat([data[i].flatten(1) for i in (1, 0, 1)]))
            torch.testing.assert_close(target, neutral + 10)
        raise InterruptedError("captured game handoff")
        yield

    host = SimpleNamespace(training_row=row, game=enter, legacy_rates=(.5, 1.5, 2.5), rates=(1., 2., 3.), training_formulation=PROFILE,
                           runtime=SimpleNamespace(identity="pinned"), rate_source="new", legacy_rate_source="old")
    run = SimpleNamespace(host=host, root=tmp_path)
    monkeypatch.setattr(image_training, "version", lambda _: "0.17.0")
    kwargs = {"formulation": None} if old else {}
    with pytest.raises(InterruptedError):
        image_training.train(run, shards, None, **kwargs)
    manifest = read_json(tmp_path / "fit/manifest.json")
    assert manifest.get("geometry") == (None if old else geometry())
    assert manifest["rate_source"] == ("old" if old else "new")
    # Abrupt exit before FULL, then normal retry after a product default change.
    with pytest.raises(InterruptedError):
        image_training.train(run, shards, None)
    with pytest.raises(ValueError, match="Saved image training formulation"):
        image_training.train(run, shards, None, formulation=PROFILE if old else None)


@pytest.mark.parametrize("source", [joint2, anima_v2])
@pytest.mark.parametrize("paired", [False, True])
def test_music_run_resumes_its_saved_training_identity(tmp_path, monkeypatch, paired, source):
    PROFILE, geometry = source.PROFILE, source.geometry
    formulation = PROFILE if paired else None
    host = NativeMusicHost("yue2", "yue2", "sample", {}, {} if formulation is None else
                           dict(formulation=formulation), {"revision": "pinned"}, None, None)
    assert host.identity.get("formulation") == formulation
    assert host.identity.get("geometry") == (None if formulation is None else geometry())
    write_json(tmp_path / "spec.json", {"product": host.identity})

    def capture(model, options, *, check):
        assert model == "yue2-3b" and options == {"formulation": formulation} and check
        raise InterruptedError

    monkeypatch.setattr(music_cli, "host_for", capture)
    with pytest.raises(InterruptedError):
        music_cli.train("yue2-3b", {}, tmp_path, "vibe")
    with pytest.raises(ValueError, match="different training formulation"):
        music_cli.train("yue2-3b", {"formulation": None if formulation else PROFILE}, tmp_path, "vibe")
