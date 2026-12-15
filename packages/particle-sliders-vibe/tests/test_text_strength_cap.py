"""A capped adapted reply invalidates its trial without entering the judge."""
from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from particle_sliders.calibration import read_calibration
from particle_sliders_vibe import text_workflow as flow
from particle_sliders_vibe.text_distill import _collect


def quiet(*_):
    pass


def answer(value=0, *, capped=False):
    return dict(text=str(value), tokens=[value] * (4096 if capped else 2),
                finish_reason="length" if capped else "stop")


class Host:
    identity = {"model": "tiny-aya", "revision": "pinned"}
    max_tokens = 4096

    def __init__(self):
        self.mixer = SimpleNamespace(close=quiet)
        self.calls = []

    def load_adapter(self, key, path, *, calibrated=True):
        with safe_open(path, framework="pt") as f:
            meta = json.loads(f.metadata()["text_vibe"])
        if calibrated:
            assert key == "replay" and read_calibration(meta).alpha == .75
        return meta

    def reply(self, prompt, *, strengths=None, profiles=None):
        if not strengths:
            return answer()
        if "replay" in strengths:
            self.calls.append("replay")
            return answer(1)
        alpha, schedule = strengths["training"], profiles["training"]
        self.calls.append((prompt, alpha, schedule))
        if (prompt, alpha, schedule) == (flow.FULL_RANK[2], 2., "early"):
            return answer(9, capped=True)
        return answer(int((alpha, schedule) == (.75, "early")))


def decide(role, images, state, questions):
    value = int(json.loads(state.split("\n", 1)[1])["answer"])
    assert value in (0, 1), "a capped reply reached the judge"
    return {"effect": value, "broken": 0}


def completed_fit(root, host, provider):
    root.mkdir()
    flow.write_json(root / "teachers.json", {"qualified": []})
    (root / "frozen-targets.pt").write_bytes(b"frozen")
    flow.write_json(root / "frozen-source.json", dict(
        teachers_sha256=flow.file_digest(root / "teachers.json"),
        targets_sha256=flow.file_digest(root / "frozen-targets.pt"),
    ))
    raw = root / "trained.safetensors"
    config = dict(identity=host.identity, updates=224, weights="raw")
    save_file(dict(a=torch.ones(1)), raw, metadata={"text_vibe": json.dumps(config)})
    record = dict(format="text-vibe-fit-v1", vibe="warm", fit=config,
                  binding=flow.teacher_search_binding(host, "warm", provider),
                  evaluation=flow.evaluation_plan("tiny-aya", host.max_tokens),
                  raw_sha256=flow.file_digest(raw), source=flow.fit_inputs(root),
                  teachers=16, frozen_rows=96)
    flow.write_json(root / "fit-complete.json", record)
    return root / "qualification" / flow.digest(record) / "ranking"


@pytest.mark.parametrize("copy_fit", [False, True])
def test_capped_probe_from_saved_reply_cannot_win_and_resumes(tmp_path, copy_fit):
    root, host = tmp_path / "fit", Host()
    provider = SimpleNamespace(endpoint="fixture", config={"judge": {"model": "fixture"}},
                               decide=Mock(side_effect=decide))
    evidence = completed_fit(root, host, provider)
    judge = flow.TextJudge(root, "warm", provider)
    prompts, controls = flow.baseline_panel(host, judge, flow.FULL_RANK, [], evidence=evidence / "off")
    probe = evidence / "on" / "early" / float(2).hex()
    # A direct comparison stays strict. This is also the journal left by the unpatched release.
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.compare(host, judge, prompts, controls, 2., "early", evidence=probe)
    capped = probe / "2.json"
    saved = capped.read_bytes()
    assert flow.read_json(capped)["score"] is None
    host.calls.clear()

    def interrupt(stage, *_):
        if stage == "replay":
            raise RuntimeError("stop before replay")

    with pytest.raises(RuntimeError, match="stop before replay"):
        flow.train_vibe(host, "warm", root, resume_fit=True, provider=provider, progress=interrupt)
    assert (flow.FULL_RANK[2], 2., "early") not in host.calls
    assert capped.read_bytes() == saved
    probes = flow.read_json(root / "strengths.json")
    bad, = [p for p in probes if (p["alpha"], p["schedule"]) == (2., "early")]
    assert bad["intact"] is False and bad["gain"] is None
    pair = bad["pairs"][2]
    assert pair["on"] == answer(9, capped=True) and pair["on_score"] is None
    assert pair["gain"] is None and pair["intact"] is False
    selection = flow.read_json(root / "confirmation-selection.json")
    assert [2., None] in selection["traces"]["early"]
    assert not (root / "publication.json").exists()
    provider.decide.reset_mock()
    host.calls.clear()
    target = tmp_path / "recovered" if copy_fit else root
    options = dict(fit_source=root) if copy_fit else dict(resume_fit=True)
    out, report = flow.train_vibe(host, "warm", target, progress=quiet, provider=provider, **options)
    assert host.calls == ["replay"]
    provider.decide.assert_not_called()
    assert report["alpha"] == .75 and report["schedule"] == "early"
    assert report["ranking"]["gain"] == 1 and report["ranking"]["intact"]
    assert report["replay_tokens"] == answer(1)["tokens"]
    assert [2., None] in report["alpha_detail"]["sweep"]
    assert read_calibration(report).alpha == .75
    assert out.is_file() and (target / capped.relative_to(root)).read_bytes() == saved


@pytest.mark.parametrize("advisory", [False, True])
def test_all_capped_still_fails_without_scoring(tmp_path, advisory):
    raw = tmp_path / "trained.safetensors"
    raw.write_bytes(b"raw")
    host = Host()
    host.reply = Mock(return_value=answer(9, capped=True))
    host.load_adapter = Mock(return_value=dict(updates=1))
    judge = flow.TextJudge(tmp_path, "warm")
    judge.reader = Mock()
    with pytest.raises(ValueError, match="No measured strength produced intact replies"):
        flow.tune_text_strength(host, judge, tmp_path, raw, 1, [(answer(), dict(effect=0, broken=0))],
                                quiet, prompts=["one"], advisory_final=advisory)
    judge.reader.decide.assert_not_called()
    assert not (tmp_path / "confirmation-selection.json").exists()


def test_existing_cap_checks_and_provider_failures_remain_strict(tmp_path):
    judge = flow.TextJudge(tmp_path, "warm")
    judge.reader = Mock()
    host = Host()
    host.reply = Mock(return_value=answer(9, capped=True))
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.measured_reply(host, judge, "teacher", saved_reply=host.reply())
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.baseline_panel(host, judge, ["control"], ["reserve"])
    with pytest.raises(ValueError, match="reached the token limit"):
        _collect(host, SimpleNamespace(names=[], branches=[]), "distill", 1., 4096)
    judge.reader.decide.assert_not_called()
    host.reply.return_value = answer()
    host.load_adapter = Mock(return_value=dict(updates=1))
    raw = tmp_path / "trained.safetensors"
    raw.write_bytes(b"raw")
    judge.reader.decide.side_effect = ValueError("provider failure")
    with pytest.raises(ValueError, match="provider failure"):
        flow.tune_text_strength(host, judge, tmp_path, raw, 1, [(answer(), dict(effect=0, broken=0))],
                                quiet, prompts=["one"])


@pytest.mark.parametrize("sealed", [False, True])
def test_scored_cap_in_saved_panel_fails_closed(tmp_path, sealed):
    prompt = "held-out"
    path = tmp_path / "0.json"
    flow.write_json(path, dict(request=dict(prompt=prompt, alpha=1., schedule="constant"),
                               reply=answer(9, capped=True), score=dict(effect=1., broken=0.)))
    host, judge = Mock(), Mock()
    with pytest.raises(ValueError, match="reached the token limit"):
        flow.compare(host, judge, [prompt], [(answer(), dict(effect=0, broken=0))],
                     1., "constant", evidence=tmp_path, sealed=sealed)
    host.reply.assert_not_called()
    judge.measure.assert_not_called()


def test_capped_probe_does_not_relax_export_replay(tmp_path):
    class WrongReplay(Host):
        def reply(self, prompt, *, strengths=None, profiles=None):
            if strengths and "replay" in strengths:
                return answer(9, capped=True)
            return super().reply(prompt, strengths=strengths, profiles=profiles)

    root, host = tmp_path / "fit", WrongReplay()
    provider = SimpleNamespace(endpoint="fixture", config={"judge": {"model": "fixture"}}, decide=decide)
    completed_fit(root, host, provider)
    with pytest.raises(ValueError, match="failed token replay"):
        flow.train_vibe(host, "warm", root, resume_fit=True, provider=provider, progress=quiet,
                        advisory_final=True)
    assert not (root / "publication.json").exists()
    assert not (root / "slider.safetensors").exists()
