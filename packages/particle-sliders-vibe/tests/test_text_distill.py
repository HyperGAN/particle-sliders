import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from particle_sliders.calibration import calibrate, read_calibration
from particle_sliders.routed_mixer import Mixer
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.text_distill import DistillationMismatch, distill_text_vibe


class RoutedScale(nn.Module):
    def forward(self, x, particles):
        return x * particles


class ToyText:
    identity = {"model": "fixture", "revision": "fixture"}

    def __init__(self, root):
        self.model = nn.Module()
        self.model.layers = nn.Sequential(nn.Linear(2, 2, bias=False))
        self.model.config = SimpleNamespace(name_or_path=str(root))
        self.tower = self.model.layers
        self.mixer = Mixer(self.tower)
        self.calls = 0
        self.budgets = set()
        self.alphas = {}

    def load_adapter(self, key, path, *, calibrated=True):
        from safetensors import safe_open
        import json

        with safe_open(path, framework="pt") as file:
            meta = json.loads((file.metadata() or {}).get("text_vibe", "{}"))
        self.alphas[key] = read_calibration(meta, warn=False).alpha if calibrated else 1.0
        teacher = load_file(path)
        branch = nn.Module()
        branch.down = nn.Linear(2, 2, bias=False)
        branch.up = nn.Linear(2, 2, bias=False)
        branch.down.weight.data.copy_(teacher["down"])
        branch.up.weight.data.copy_(teacher["up"])
        branch.routed = RoutedScale()
        branch.forward = lambda x, particles: branch.up(branch.routed(branch.down(x), particles))
        self.mixer.add(key, SimpleNamespace(names=["0"], branches=[branch], particles=torch.tensor([1.5, 2.0])))

    def reply(self, prompt, *, strengths=None, max_tokens=None):
        self.calls += 1
        self.budgets.add(max_tokens)
        # Like TextModel: strength is relative to the export's searched alpha.
        strengths = {key: value * self.alphas.get(key, 1.0) for key, value in (strengths or {}).items()}
        scale = 1.0 if prompt.startswith("train") else 2.0
        inputs = torch.tensor([[[scale, 0.0], [0.0, scale], [1.0, -1.0]]])
        with self.mixer.scales(strengths or {}):
            tokens = self.tower(inputs).argmax(dim=-1).flatten().tolist()
            return {"tokens": tokens, "text": "".join(str(token) for token in tokens)}


@pytest.mark.parametrize("panel", ["ranking", "confirmation"])
@pytest.mark.parametrize("budget,expected_budget", [(96, 16), (4096, 4096)])
def test_completed_text_vibe_replays_a_bound_portable_lora(tmp_path, panel, budget, expected_budget):
    host = ToyText(tmp_path)
    teacher = tmp_path / "slider.safetensors"
    save_file({"up": torch.eye(2), "down": 0.5 * torch.eye(2)}, teacher)
    journal = tmp_path / "teachers.json"
    write_json(journal, {"qualified": [{"prompt": "train one"}, {"prompt": "train two"}]})
    fit = {"source": {"teachers_sha256": file_digest(journal)}, "binding": {"max_tokens": budget}}
    write_json(tmp_path / "fit-complete.json", fit)
    confirmation = {"status": "measured", "intact": True, "gain": 0.4, "pairs": [{"prompt": "held out"}]}
    if panel == "confirmation":
        write_json(tmp_path / "confirmation.json", confirmation)
    write_json(tmp_path / "publication.json", {
        "adapter_sha256": file_digest(teacher), "fit_sha256": digest(fit),
        "report": {"identity": host.identity, "alpha": 1.25, "schedule": "constant", panel: confirmation},
    })

    weights, config, receipt = distill_text_vibe(host, tmp_path)
    assert host.budgets == {expected_budget}
    assert receipt["identity"]["teacher_sha256"] == file_digest(teacher)
    assert receipt["calibration_cases"] == 2 and receipt["held_out_cases"] == 1
    assert receipt["replay_tokens"] == 3 and receipt["held_out_relative_sse"][0] < 0.001
    assert receipt["sample"]["prompt"] == "held out"
    assert all(len(receipt["sample"][role]) == 3 for role in ("off", "particle", "regular"))
    metadata = read_json(config)
    assert metadata["target_modules"] == ["layers.0"]
    assert metadata["base_model_name_or_path"] is None
    state = load_file(weights)
    a = state["base_model.model.layers.0.lora_A.weight"]
    b = state["base_model.model.layers.0.lora_B.weight"]
    torch.testing.assert_close(b @ a, 1.25 * torch.diag(torch.tensor([0.75, 1.0])), rtol=0.02, atol=0.01)

    calls = host.calls
    assert distill_text_vibe(host, tmp_path) == (weights, config, receipt)
    assert host.calls == calls
    report = weights.with_name("distillation.json")
    old = dict(receipt)
    old.pop("sample")
    write_json(report, old)
    assert distill_text_vibe(host, tmp_path) == (weights, config, receipt)
    assert host.calls == calls + 3
    assert file_digest(weights) == receipt["files"][weights.name]
    config.write_text("{}")
    with pytest.raises(ValueError, match="artifact changed"):
        distill_text_vibe(host, tmp_path)
    journal.write_text("{}")
    with pytest.raises(ValueError, match="inputs differ from the completed fit"):
        distill_text_vibe(host, tmp_path)


def test_legacy_text_run_checks_raw_and_replays_teacher_before_distillation(tmp_path):
    host = ToyText(tmp_path)
    state = {"up": torch.eye(2), "down": 0.5 * torch.eye(2)}
    raw = tmp_path / "trained.safetensors"
    teacher = tmp_path / "slider.safetensors"
    save_file(state, raw)
    save_file(state, teacher, metadata={"format": "qualified"})
    journal = tmp_path / "teachers.json"
    write_json(journal, {"qualified": [{"prompt": "train one"}]})
    targets = tmp_path / "frozen-targets.pt"
    targets.write_bytes(b"frozen response fixture")
    write_json(tmp_path / "frozen-source.json", {
        "format": "text-vibe-frozen-v1", "identity": host.identity,
        "teachers_sha256": file_digest(journal), "targets_sha256": file_digest(targets),
    })
    host.load_adapter("original", teacher)
    replay = host.reply("held out", strengths={"original": 1.25}, max_tokens=96)
    confirmation = {"intact": True, "gain": 0.4, "pairs": [{"prompt": "held out", "on": replay}]}
    write_json(tmp_path / "confirmation.json", confirmation)
    write_json(tmp_path / "result.json", {
        "identity": host.identity, "alpha": 1.25, "schedule": "constant",
        "confirmation": confirmation, "replay_tokens": replay["tokens"],
        "frozen_sha256": file_digest(targets), "raw_sha256": file_digest(raw),
    })
    _, _, receipt = distill_text_vibe(host, tmp_path)
    assert receipt["identity"]["teacher_sha256"] == file_digest(teacher)
    save_file({"up": 2 * torch.eye(2), "down": 0.5 * torch.eye(2)}, teacher)
    with pytest.raises(ValueError, match="released legacy text adapter differs"):
        distill_text_vibe(host, tmp_path)


def calibrated_run(tmp_path, alpha=1.25):
    """A new-format run: the export carries its searched alpha, so the teacher serves it at 1.0."""
    host = ToyText(tmp_path)
    teacher = tmp_path / "slider.safetensors"
    meta = dict(schedule="constant", **calibrate(alpha, method="fit-sweep+ranking", gain=1.0, intact=True,
                                                  sweep=[[1.0, 0.5], [alpha, 1.0]]))
    save_file({"up": torch.eye(2), "down": 0.5 * torch.eye(2)}, teacher,
              metadata={"text_vibe": json.dumps(meta)})
    journal = tmp_path / "teachers.json"
    write_json(journal, {"qualified": [{"prompt": "train one"}, {"prompt": "train two"}]})
    fit = {"source": {"teachers_sha256": file_digest(journal)}, "binding": {"max_tokens": 96}}
    write_json(tmp_path / "fit-complete.json", fit)
    host.load_adapter("source", teacher)
    calibrated = host.reply("held out", strengths={"source": 1.0}, max_tokens=16)
    host.mixer.close()
    off = host.reply("held out", max_tokens=16)
    ranking = {"alpha": alpha, "schedule": "constant", "gain": 1.0, "intact": True, "pairs": [
        {"prompt": "held out", "off": off, "off_score": {"effect": 0.0, "broken": 0.0},
         "on": calibrated, "gain": 1.0, "intact": True}]}
    write_json(tmp_path / "publication.json", {
        "adapter_sha256": file_digest(teacher), "fit_sha256": digest(fit),
        "report": dict(meta, identity=host.identity, ranking=ranking),
    })
    return host, teacher, calibrated


def test_calibrated_teacher_is_distilled_at_its_searched_dose(tmp_path):
    host, teacher, _ = calibrated_run(tmp_path)
    weights, _, receipt = distill_text_vibe(host, tmp_path)
    assert receipt["identity"]["strength"] == 1.25
    state = load_file(weights)
    a = state["base_model.model.layers.0.lora_A.weight"]
    b = state["base_model.model.layers.0.lora_B.weight"]
    # Same target as the raw-teacher fixture at 1.25: the calibrated dose, not raw 1.0.
    torch.testing.assert_close(b @ a, 1.25 * torch.diag(torch.tensor([0.75, 1.0])), rtol=0.02, atol=0.01)
    from safetensors import safe_open

    with safe_open(weights, framework="pt") as file:
        record = json.loads(file.metadata()["text_distillation"])
    found = read_calibration(record)
    assert found.alpha == 1.0 and found.detail["method"] == "distilled-to-source"
    assert found.detail["source_alpha"] == 1.25 and found.confirmation == "not-run"
    assert receipt["sample"]["particle"] == receipt["sample"]["regular"]


def test_export_v2_teacher_verifies_fitted_and_delivered_tensors_before_cache_reuse(tmp_path, v2_proof):
    from particle_sliders_vibe import weight_export

    host, teacher, _ = calibrated_run(tmp_path)
    raw = tmp_path / "trained.safetensors"
    save_file(load_file(teacher), raw)
    fitted = weight_export.bind(raw, v2_proof)
    served = weight_export.bind(teacher, fitted)
    assert fitted["sha256"] != served["sha256"]
    fit_path, publication_path = tmp_path / "fit-complete.json", tmp_path / "publication.json"
    fit = dict(read_json(fit_path), fit={"export_policy": fitted["policy"]},
               raw_sha256=fitted["sha256"], export_v2=fitted)
    write_json(fit_path, fit)
    publication = dict(read_json(publication_path), fit_sha256=digest(fit))
    publication["report"].update(export_policy=served["policy"], export_v2=served, raw_sha256=fitted["sha256"])
    write_json(publication_path, publication)
    weights, _, receipt = distill_text_vibe(host, tmp_path)
    assert receipt["identity"]["teacher_export_sha256"] == digest(served)
    state = load_file(weights)
    a = state["base_model.model.layers.0.lora_A.weight"]
    b = state["base_model.model.layers.0.lora_B.weight"]
    torch.testing.assert_close(b @ a, 1.25 * torch.diag(torch.tensor([.75, 1.])), rtol=.02, atol=.01)
    write_json(weight_export.sidecar(teacher), dict(served, sha256="0" * 64))
    with pytest.raises(ValueError):
        distill_text_vibe(host, tmp_path)
    write_json(weight_export.sidecar(teacher), served)
    # Even a consistent replacement receipt cannot make two sets of weights equal.
    save_file(dict(load_file(teacher), up=2 * torch.eye(2)), raw)
    changed = dict(fitted, sha256=file_digest(raw))
    write_json(weight_export.sidecar(raw), changed)
    fit.update(export_v2=changed, raw_sha256=changed["sha256"])
    write_json(fit_path, fit)
    publication["report"]["raw_sha256"] = changed["sha256"]
    write_json(publication_path, dict(publication, fit_sha256=digest(fit)))
    with pytest.raises(ValueError, match="Released text weights"):
        distill_text_vibe(host, tmp_path)


def test_distilled_lora_must_reproduce_the_calibrated_effect_at_one(tmp_path):
    host, _, calibrated = calibrated_run(tmp_path)
    judge = SimpleNamespace(measure=lambda prompt, reply: {
        "effect": float(reply["tokens"] == calibrated["tokens"]), "broken": 0.0})
    weights, _, receipt = distill_text_vibe(host, tmp_path, judge=judge)
    acceptance = receipt["acceptance"]
    assert acceptance["passed"] and acceptance["gain"] == acceptance["source_gain"] == 1.0
    from safetensors import safe_open

    with safe_open(weights, framework="pt") as file:
        found = read_calibration(json.loads(file.metadata()["text_distillation"]))
    assert found.confirmation == "passed" and found.detail["gain"] == 1.0


def test_distillation_that_misses_the_calibrated_effect_fails(tmp_path):
    host, _, _ = calibrated_run(tmp_path)
    weak = SimpleNamespace(measure=lambda prompt, reply: {"effect": 0.5, "broken": 0.0})
    with pytest.raises(DistillationMismatch, match="must not ship"):
        distill_text_vibe(host, tmp_path, judge=weak)
    receipt = read_json(tmp_path / "distillation" / "distillation.json")
    assert receipt["acceptance"]["passed"] is False and receipt["acceptance"]["gain"] == 0.5
    # A later run does not quietly hand back the failed adapter.
    with pytest.raises(DistillationMismatch):
        distill_text_vibe(host, tmp_path)
