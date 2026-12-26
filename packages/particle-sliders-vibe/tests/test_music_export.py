"""Exercise the release boundary with real CPU projection calibration."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from particle_sliders_vibe import read_json, weight_export, write_json
from particle_sliders_vibe.music_native import _song_groups, train_raw
from particle_sliders_vibe.music_workflow import _selected_export, final_checkpoint


def test_histories_and_taps_are_grouped_by_song():
    rows = [dict(lyrics=lyrics, history_ids=[history])
            for lyrics in ("first", "second") for history in (1, 2)]
    groups = _song_groups(rows, 12)
    assert len(groups) == 12
    assert len(set(groups[:6])) == len(set(groups[6:])) == 1
    assert groups[0] != groups[6]
    tokens = [dict(neutral_ids=[10, 3, offset], history_tokens=1) for offset in (7, 9)]
    assert len(set(_song_groups(tokens, 2))) == 1
    with pytest.raises(ValueError, match="response bank"):
        _song_groups(rows, 11)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_music_full_and_early_snapshots_stay_live(tmp_path, projection_game, monkeypatch, custom, legacy):
    import torch
    from safetensors.torch import load_file, save_file
    from particle_sliders import response
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders.lifecycle import SessionConfig
    from particle_sliders_vibe import file_digest

    root = tmp_path
    source = [dict(lyrics=str(i // 2)) for i in range(len(projection_game.rows))]
    inputs = root / "fit-inputs.json"
    write_json(inputs, {"rows": source})
    config_path = root / "fit/config.json"
    if legacy:
        previous = SessionConfig("toy", "music-vibe-" + file_digest(inputs), rows=source, steps=4, seed=1)
        write_json(config_path, previous.as_dict())
    game = projection_game
    game.completed_steps = 0
    game.signature = {"rows_sha256": "fixture"}
    original = game.network.up.weight.detach().clone()
    opened, observed = [], []

    @contextmanager
    def observation():
        observed.append("enter")
        yield
        observed.append("exit")

    def update(*, stop_after, on_step):
        assert torch.equal(game.network.up.weight, original)
        game.completed_steps = stop_after
        on_step({"step": stop_after})

    def save(path):
        torch.save(game.network.up.weight.detach(), path)

    def inference(path, *, selection):
        assert selection == "raw"
        save(path)

    def candidate(run, path):
        save_file(run.game.network.state_dict(), path)

    @contextmanager
    def open_fit(config, *, resume=None):
        opened.append(config.as_dict())
        yield SimpleNamespace(game=game, checkpoint=save, train=update, export_inference=inference,
                              binding=SimpleNamespace(observation=observation))

    monkeypatch.setattr(response, "open_response", open_fit)

    def fit():
        return train_raw(root, "toy", {}, source, 4, 1, lambda *_: None, open_fit=open_fit if custom else None,
                         export=candidate if custom else None)

    checkpoints = fit()
    assert checkpoints == fit()
    assert len(opened) == 1
    assert observed == ([] if legacy else ["enter", "exit"])
    assert torch.equal(game.network.up.weight, original)
    for checkpoint in checkpoints:
        path = root / checkpoint["path"]
        full = torch.load(path.with_name("training.pt"), weights_only=True)
        assert torch.equal(full, original)
        exported = load_file(path)["up.weight"] if custom else torch.load(path, weights_only=True)
        assert torch.equal(exported, full) == (legacy or checkpoint["step"] < 4)
        assert weight_export.sidecar(path).exists() == (not legacy and checkpoint["step"] == 4)
    raw = final_checkpoint(checkpoints, 4)
    proof = _selected_export(root, raw)
    if legacy:
        assert proof is None and read_json(config_path) == opened[0]
    else:
        assert read_json(config_path)["export_policy"] == EXPORT_V2
        path = root / raw["path"]
        assert proof == verify_receipt(path)
        assert proof["status"] == "calibrated"
        receipt = path.with_name("receipt.json")
        record = read_json(receipt)
        del record["export_v2"]
        write_json(receipt, record)
        with pytest.raises(ValueError, match="Export V2"):
            fit()
