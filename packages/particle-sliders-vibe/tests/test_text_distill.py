from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from particle_sliders.routed_mixer import Mixer
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.text_distill import distill_text_vibe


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

    def load_adapter(self, key, path):
        teacher = load_file(path)
        branch = nn.Module()
        branch.down = nn.Linear(2, 2, bias=False)
        branch.up = nn.Linear(2, 2, bias=False)
        branch.down.weight.data.copy_(teacher["down"])
        branch.up.weight.data.copy_(teacher["up"])
        branch.routed = RoutedScale()
        branch.forward = lambda x, particles: branch.up(branch.routed(branch.down(x), particles))
        self.mixer.add(key, SimpleNamespace(names=["0"], branches=[branch], particles=torch.tensor([1.5, 2.0])))

    def reply(self, prompt, *, strengths=None, max_tokens):
        self.calls += 1
        scale = 1.0 if prompt.startswith("train") else 2.0
        inputs = torch.tensor([[[scale, 0.0], [0.0, scale], [1.0, -1.0]]])
        with self.mixer.scales(strengths or {}):
            tokens = self.tower(inputs).argmax(dim=-1).flatten().tolist()
            return {"tokens": tokens, "text": "".join(str(token) for token in tokens)}


def test_completed_text_vibe_replays_a_bound_portable_lora(tmp_path):
    host = ToyText(tmp_path)
    teacher = tmp_path / "slider.safetensors"
    save_file({"up": torch.eye(2), "down": 0.5 * torch.eye(2)}, teacher)
    journal = tmp_path / "teachers.json"
    write_json(journal, {"qualified": [{"prompt": "train one"}, {"prompt": "train two"}]})
    fit = {"source": {"teachers_sha256": file_digest(journal)}}
    write_json(tmp_path / "fit-complete.json", fit)
    confirmation = {"status": "measured", "intact": True, "gain": 0.4, "pairs": [{"prompt": "held out"}]}
    write_json(tmp_path / "confirmation.json", confirmation)
    write_json(tmp_path / "publication.json", {
        "adapter_sha256": file_digest(teacher), "fit_sha256": digest(fit),
        "report": {"identity": host.identity, "alpha": 1.25, "schedule": "constant", "confirmation": confirmation},
    })

    weights, config, receipt = distill_text_vibe(host, tmp_path)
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
