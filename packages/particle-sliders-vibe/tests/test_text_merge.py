"""Single-file text unions replay signed source schedules on the normal reply path."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("particlegan")
from safetensors.torch import load_file, save_file
from particle_sliders_vibe.text_merge import merge
from particle_sliders_vibe.text_model import FORMAT, PROJECTIONS, TextAdapter, TextModel


class Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        layer = torch.nn.Module()
        layer.self_attn = torch.nn.Module()
        for name in PROJECTIONS:
            setattr(layer.self_attn, name, torch.nn.Linear(16, 16, bias=False))
        self.layers = torch.nn.ModuleList([layer])

    def forward(self, features):
        return self.layers[0].self_attn.q_proj(features)

    def generate(self, *, input_ids, max_new_tokens, **kwargs):
        probe = torch.linspace(-1, 1, 16).unsqueeze(0)
        self.responses = torch.stack([self(probe) for _ in range(max_new_tokens)])
        tokens = self.responses.argmax(-1).T
        return torch.cat((input_ids, tokens), dim=1)


class Host(TextModel):
    def encode(self, prompt, cue=""):
        return torch.tensor([[1]])


def native_path(folder, name, tower, seed, schedule, *, particlegan="0.12.0"):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = TextAdapter(tower)
        for b in adapter.branches:
            torch.nn.init.uniform_(b.up.weight)
    meta = dict(format=FORMAT, identity={"model": "tiny-aya"}, targets=adapter.names,
                weights="raw", ema_decay=None, particlegan=particlegan, schedule=schedule, alpha=2.)
    path = folder / f"{name}.safetensors"
    save_file(adapter.state_dict(), path, metadata={"text_vibe": json.dumps(meta)})
    return path


def pack(tmp_path, name, pairs):
    path = tmp_path / f"{name}.safetensors"
    result = merge(dict(model="tiny-aya", sources=[{"path": p, "weight": w} for p,w in pairs], output=path))
    assert result["scores"]["ensemble_retention"] == 1
    assert min(result["scores"]["block_retention"]) == 1
    return path


@pytest.mark.parametrize("particlegan", ["0.16.2", "0.17.0"])
def test_signed_token_schedules_and_nested_file_survive_source_removal(tmp_path, particlegan):
    tower = Tower()
    first = native_path(tmp_path, "one", tower, 11, "early")
    second = native_path(tmp_path, "two", tower, 12, "late", particlegan=particlegan)
    blend = pack(tmp_path, "blend", [(first, -1.), (second, .5)])
    nested = pack(tmp_path, "nested", [(blend, .5), (first, .25)])
    host = Host(tower, SimpleNamespace(pad_token_id=0, decode=lambda *_a, **_k:"pass"),
                tower, {"model":"tiny-aya"})
    host.load_adapter("a", first)
    host.load_adapter("b", second)
    first.unlink()
    second.unlink()
    blend.unlink()
    metadata = host.load_adapter("saved", nested)
    assert metadata["alpha"] == 1.
    assert metadata["particlegan"] == "0.17.0"
    for strength in (0., 1., -.5, 2.):
        host.reply("test", strengths={"a":-.25*strength, "b":.25*strength}, max_tokens=10)
        original = tower.responses
        host.reply("test", strengths={"saved":strength}, max_tokens=10)
        torch.testing.assert_close(original, tower.responses)
    assert not torch.allclose(original[0], original[4])
    assert not torch.allclose(original[4], original[8])


def test_reject_wrong_identity_and_damaged_block_before_attaching(tmp_path):
    tower = Tower()
    a = native_path(tmp_path, "one", tower, 11, "early")
    b = native_path(tmp_path, "two", tower, 12, "late")
    from safetensors import safe_open
    with safe_open(str(b), framework="pt") as f:
        meta = json.loads(f.metadata()["text_vibe"])
    meta["identity"]["revision"] = "other"
    save_file(load_file(b), b, metadata={"text_vibe":json.dumps(meta)})
    target = tmp_path / "out.safetensors"
    with pytest.raises(ValueError, match="identity"):
        pack(tmp_path, "out", [(a, 1), (b, 1)])
    assert not target.exists()
    blend = pack(tmp_path, "same", [(a, 1), (a, -0.3)])
    with safe_open(str(blend), framework="pt") as f:
        metadata = f.metadata()
    tensors = load_file(blend)
    tensors["block.0"][-1] ^= 42
    save_file(tensors, blend, metadata=metadata)
    host = Host(tower, None, tower, {"model":"tiny-aya"})
    with pytest.raises((ValueError, RuntimeError)):
        host.load_adapter("saved", blend)
    assert not host.mixer.adapters and not host.mixer.handles
