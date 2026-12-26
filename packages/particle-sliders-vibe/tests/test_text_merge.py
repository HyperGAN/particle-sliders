"""Single-file text unions replay signed source schedules on the normal reply path."""
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("particlegan")
from safetensors.torch import load_file, save_file
from particle_sliders_vibe.text_merge import merge
from particle_sliders_vibe.text_model import (
    CYCLE28_PROFILE, PAIRED_FORMAT, PAIRED_PG_VERSION, PROFILE, PROFILE_FORMATS, geometry, FORMAT, LEGACY_FORMAT, LEGACY_PG_VERSION, PG_VERSION, PROJECTIONS, TextAdapter, TextModel,
)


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


def native_path(folder, name, tower, seed, schedule, release=PG_VERSION, *, paired=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = TextAdapter(tower, formulation=paired)
        for b in adapter.branches:
            torch.nn.init.uniform_(b.up.weight)
    meta = dict(format=LEGACY_FORMAT if release == LEGACY_PG_VERSION else FORMAT,
                identity={"model": "tiny-aya"}, targets=adapter.names,
                weights="raw", ema_decay=None, particlegan=release, schedule=schedule, alpha=2.)
    if paired:
        meta.update(format=PROFILE_FORMATS[paired], formulation=paired, geometry=geometry(paired, pg_version=release))
    path = folder / f"{name}.safetensors"
    save_file(adapter.state_dict(), path, metadata={"text_vibe": json.dumps(meta)})
    return path


def pack(tmp_path, name, pairs):
    path = tmp_path / f"{name}.safetensors"
    result = merge(dict(model="tiny-aya", sources=[{"path": p, "weight": w} for p,w in pairs], output=path))
    assert result["scores"]["ensemble_retention"] == 1
    assert min(result["scores"]["block_retention"]) == 1
    return path


@pytest.mark.parametrize(("release", "paired"), [
    (LEGACY_PG_VERSION, None), ("0.16.0", None), ("0.16.2", None),
    ("0.16.2", CYCLE28_PROFILE), (PG_VERSION, None), (PAIRED_PG_VERSION, CYCLE28_PROFILE),
    ("0.17.0", None), ("0.17.0", CYCLE28_PROFILE), ("0.17.0", PROFILE),
    ("0.18.0", None), ("0.18.0", CYCLE28_PROFILE), ("0.18.0", PROFILE),
    ("0.18.1", None), ("0.18.1", CYCLE28_PROFILE), ("0.18.1", PROFILE),
    ("0.19.0", None), ("0.19.0", CYCLE28_PROFILE), ("0.19.0", PROFILE),
    ("0.19.1", None), ("0.19.1", CYCLE28_PROFILE), ("0.19.1", PROFILE),
    ("0.20.0", None), ("0.20.0", CYCLE28_PROFILE), ("0.20.0", PROFILE),
    (PAIRED_PG_VERSION, PROFILE),
])
def test_signed_token_schedules_and_nested_file_survive_source_removal(tmp_path, release, paired):
    tower = Tower()
    first = native_path(tmp_path, "one", tower, 11, "early", release, paired=paired)
    second = native_path(tmp_path, "two", tower, 12, "late", release, paired=paired)
    blend = pack(tmp_path, "blend", [(first, -1.), (second, .5)])
    nested = pack(tmp_path, "nested", [(blend, .5), (first, .25)])
    host = Host(tower, SimpleNamespace(pad_token_id=0, decode=lambda *_a, **_k:"pass"),
                tower, {"model":"tiny-aya"})
    host.load_adapter("a", first)
    host.load_adapter("b", second)
    first.unlink()
    second.unlink()
    blend.unlink()
    meta = host.load_adapter("saved", nested)
    assert meta["alpha"] == 1.
    assert meta["particlegan"] == release
    if paired:
        expected_preset = (
            "unified_v22" if release in ("0.20.0", "0.20.1")
            else "unified_v21" if release in ("0.19.0", "0.19.1")
            else "unified_v20" if release in ("0.18.0", "0.18.1")
            else "unified_v17"
        )
        assert meta["geometry"]["preset"] == expected_preset
    for strength in (0., 1., -.5, 2.):
        host.reply("test", strengths={"a":-.25*strength, "b":.25*strength}, max_tokens=10)
        original = tower.responses
        host.reply("test", strengths={"saved":strength}, max_tokens=10)
        torch.testing.assert_close(original, tower.responses)
    assert not torch.allclose(original[0], original[4])
    assert not torch.allclose(original[4], original[8])


def test_merge_rejects_sources_with_different_training_releases(tmp_path):
    tower = Tower()
    old = native_path(tmp_path, "old", tower, 11, "early", LEGACY_PG_VERSION)
    new = native_path(tmp_path, "new", tower, 12, "late")
    with pytest.raises(ValueError, match="same ParticleGAN training release"):
        pack(tmp_path, "mixed", [(old, 1.), (new, 1.)])
    assert not (tmp_path / "mixed.safetensors").exists()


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


@pytest.mark.parametrize("active", [False, True])
def test_invalid_native_weights_leave_adapter_slot_reusable(tmp_path, active):
    tower = Tower()
    host = Host(tower, None, tower, {"model": "tiny-aya"})
    good = native_path(tmp_path, "good", tower, 7, "early")
    if active:
        host.load_adapter("already-loaded", good)

    original_adapters = host.mixer.adapters.copy()
    original_handles = list(host.mixer.handles)
    original_strengths = host.mixer.strengths.copy()
    original_profiles = host.profiles.copy()
    from safetensors import safe_open
    with safe_open(good, framework="pt") as f:
        meta = f.metadata()
    invalid = load_file(good)
    del invalid["particles"]
    bad = tmp_path / "bad.safetensors"
    save_file(invalid, bad, metadata=meta)
    with pytest.raises(RuntimeError, match="Missing key"):
        host.load_adapter("candidate", bad)
    assert host.mixer.adapters == original_adapters
    assert host.mixer.handles == original_handles
    assert host.mixer.strengths == original_strengths
    assert host.profiles == original_profiles
    host.load_adapter("candidate", good)
    assert host.profiles["candidate"] == "early"


@pytest.mark.parametrize("load_from", ["new", "raw", "union"])
def test_interrupted_text_hook_registration_restores_mixer(tmp_path, monkeypatch, load_from):
    tower = Tower()
    host = Host(tower, None, tower, {"model": "tiny-aya"})
    adapter = native_path(tmp_path, "good", tower, 7, "early")
    if load_from == "union":
        adapter = pack(tmp_path, "blend", [(adapter, .5), (adapter, .5)])

    def attach():
        if load_from == "new":
            host.new_adapter("slot")
        else:
            host.load_adapter("slot", adapter)

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted hook registration")

    # Fail after the first target already has a forward hook.
    second = getattr(tower.layers[0].self_attn, PROJECTIONS[1])
    with host.mixer.scales({"slot": .25, "other": 4.}):
        with monkeypatch.context() as patch:
            patch.setattr(second, "register_forward_hook", interrupt)
            with pytest.raises(RuntimeError, match="interrupted hook"):
                attach()
        assert host.mixer.adapters == {}
        assert host.mixer.strengths == {"slot": .25, "other": 4.}
        assert host.mixer.handles == []
        assert not any(m._forward_hooks for m in tower.modules())
        assert host.profiles == {}
        attach()
        assert list(host.mixer.adapters) == ["slot"]
        assert len(host.mixer.handles) == len(PROJECTIONS)
        active = host.mixer.adapters["slot"]
        handles = host.mixer.handles.copy()
        with host.mixer.scales({"slot": .75}):
            with pytest.raises(ValueError, match="Duplicate adapter"):
                attach()
            assert host.mixer.adapters == {"slot": active}
            assert host.mixer.handles == handles
            assert host.mixer.strengths == {"slot": .75}


def test_archived_and_cycle28_projections_share_one_rack():
    tower = Tower()
    host = Host(tower, None, tower, {"model": "tiny-aya"})
    names = [f"layers.0.self_attn.{name}" for name in PROJECTIONS]
    old = TextAdapter(tower, names=names[1:3], formulation=None)
    new = TextAdapter(tower, names=names)
    for adapter in (old, new):
        for branch in adapter.branches:
            torch.nn.init.uniform_(branch.up.weight)
    host.mixer.add("old", old)
    host.mixer.add("new", new)
    assert len(host.mixer.handles) == len(names)
    x = torch.rand(1, 16)
    layer = tower.get_submodule(names[1])
    baseline = layer(x)
    with host.mixer.scales({"old": -1, "new": .5}):
        expected = baseline + new.branches[1](x, new.particles) * .5 - old.branches[0](x, old.particles)
        torch.testing.assert_close(layer(x), expected)
    host.mixer.close()
    assert torch.equal(layer(x), baseline)


def test_archived_inkling_qo_union_uses_its_recorded_placement(tmp_path):
    tower = torch.nn.Module()
    tower.layers = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
    for layer in tower.layers:
        layer.self_attn = torch.nn.Module()
        for name in ("q_proj", "o_proj"):
            wrapped = torch.nn.Module()
            wrapped.linear = torch.nn.Linear(4, 4, bias=False)
            setattr(layer.self_attn, name, wrapped)
    names = [f"layers.{i}.self_attn.{part}.linear" for i in range(2) for part in ("q_proj", "o_proj")]
    adapter = TextAdapter(tower, names=names, formulation=None)
    for branch in adapter.branches:
        torch.nn.init.uniform_(branch.up.weight)
    identity = {"model": "inkling-2-mini", "protocol": "all-layers-qo-v2"}
    meta = dict(format=FORMAT, identity=identity, targets=names, weights="raw", ema_decay=None,
                particlegan=PG_VERSION)
    source = tmp_path / "archive.safetensors"
    save_file(adapter.state_dict(), source, metadata={"text_vibe": json.dumps(meta)})
    out = tmp_path / "union.safetensors"
    result = merge(dict(model="inkling-2-mini", output=out,
                        sources=[{"path": source, "weight": value} for value in (.5, -.25)]))
    assert result["scores"]["projections"] == 4
    host = Host(tower, None, tower, identity)
    host.load_adapter("blend", out)
    x = torch.randn(1, 4)
    module = tower.layers[1].self_attn.o_proj.linear
    expected = module(x) + .25 * adapter.branches[-1](x, adapter.particles)
    with host.mixer.scales({"blend": 1.}):
        torch.testing.assert_close(module(x), expected)


@pytest.mark.parametrize("formulation", [CYCLE28_PROFILE, PROFILE])
def test_product_can_reopen_an_earlier_paired_target_layout(tmp_path, monkeypatch, formulation):
    from particle_sliders_vibe import text_merge
    tower = Tower()
    old = ("layers.0.self_attn.q_proj",)
    current = tuple(f"layers.0.self_attn.{name}" for name in PROJECTIONS)
    backend = SimpleNamespace(targets=current, formulation_targets=current, formulation_target_history=(old,))
    monkeypatch.setattr(text_merge, "text_backend", lambda _: backend)
    monkeypatch.setattr(text_merge, "available_text_backends", lambda: {"product"})
    identity = {"model": "product"}

    class Product(Host):
        def adapter_for_raw(self, key, meta):
            assert meta["targets"] == list(old)
            adapter = TextAdapter(self.tower, names=old, formulation=meta["formulation"])
            self.mixer.add(key, adapter)
            return adapter

    host = Product(tower, None, tower, identity)
    source = tmp_path / "archive.safetensors"
    adapter = TextAdapter(tower, names=old, formulation=formulation)
    torch.nn.init.uniform_(adapter.branches[0].up.weight)
    meta = dict(format=PROFILE_FORMATS[formulation], identity=identity, formulation=formulation,
                geometry=geometry(formulation),
                targets=list(old), weights="raw", ema_decay=None, particlegan=PAIRED_PG_VERSION)
    save_file(adapter.state_dict(), source, metadata={"text_vibe": json.dumps(meta)})
    assert host.load_adapter("v1", source)["targets"] == list(old)
    host.mixer.close()
    output = tmp_path / "union.safetensors"
    request = dict(model="product", output=output, sources=[{"path": source, "weight": n} for n in (.25, .75)])
    merge(request)
    host.load_adapter("union", output)
    x = torch.randn(1, 16)
    layer = tower.get_submodule(old[0])
    expected = layer(x) + adapter.branches[0](x, adapter.particles)
    with host.mixer.scales({"union": 1.}):
        torch.testing.assert_close(layer(x), expected)
    backend.formulation_target_history = ()
    with pytest.raises(ValueError, match="Unexpected text attention targets"):
        host.load_adapter("unknown", output)


def test_calibrated_sources_serve_and_merge_relative_to_their_searched_alpha(tmp_path):
    from particle_sliders import calibration as cal

    tower = Tower()
    first = native_path(tmp_path, "one", tower, 21, "constant")
    second = native_path(tmp_path, "two", tower, 22, "late")
    host = Host(tower, SimpleNamespace(pad_token_id=0, decode=lambda *_a, **_k: "pass"),
                tower, {"model": "tiny-aya"})
    # A legacy export (bare top-level alpha) still serves raw, and says so loudly.
    with pytest.warns(cal.UncalibratedWarning):
        host.load_adapter("raw", first)
    host.reply("test", strengths={"raw": 3.0}, max_tokens=6)
    raw = tower.responses
    calibrated = []
    for path, alpha in ((first, 3.0), (second, 0.5)):
        fields = cal.calibrate(alpha, method="fit-sweep+ranking", gain=0.5, intact=True)
        calibrated.append(cal.stamp(path, path.with_name(path.stem + "-calibrated.safetensors"), fields))
    host.load_adapter("a", calibrated[0])
    host.reply("test", strengths={"a": 1.0}, max_tokens=6)
    # Strength 1.0 on the calibrated export is the raw export at its searched alpha.
    torch.testing.assert_close(tower.responses, raw)
    host.load_adapter("b", calibrated[1])
    union = pack(tmp_path, "calibrated-union", [(calibrated[0], 1.0), (calibrated[1], -.5)])
    meta = host.load_adapter("union", union)
    assert cal.read_calibration(meta).detail["method"] == "merge-of-calibrated-sources"
    for strength in (1., .5, -2.):
        host.reply("test", strengths={"a": strength, "b": -.5 * strength}, max_tokens=6)
        expected = tower.responses
        host.reply("test", strengths={"union": strength}, max_tokens=6)
        torch.testing.assert_close(tower.responses, expected)
