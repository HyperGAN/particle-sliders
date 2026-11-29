import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from particle_slider_merging.lora import concat_factors, merge


def test_signed_sparse_diffusers_rank_and_alpha_patterns(tmp_path):
    paths = [tmp_path / f"{i}.safetensors" for i in range(2)]
    rng = torch.Generator().manual_seed(144)
    weights = [0.65, -1.25]
    truth = {}
    for i, path in enumerate(paths):
        targets = ["cross.to_q", "to_v"] if i else ["cross.to_q"]
        rank = 24 if i else 7
        state = {}
        for name in targets:
            a = torch.randn(rank, 14, generator=rng)
            b = torch.randn(11, rank, generator=rng)
            state["transformer." + name + ".lora_A.weight"] = a
            state["transformer." + name + ".lora_B.weight"] = b
            alpha = 2.0 if name == "to_v" else 4.0
            # Source 2 uses rsLoRA.
            gain = alpha / (rank ** .5 if i else rank)
            truth[name] = truth.get(name, 0.) + weights[i] * gain * (b.double() @ a.double())
        meta = {"transformer.r": rank, "transformer.lora_alpha": 4.,
                "transformer.alpha_pattern": {"to_v": 2.}, "transformer.use_rslora": bool(i)}
        save_file(state, str(path), {"lora_adapter_metadata": json.dumps(meta)})
    out = tmp_path / "merged.safetensors"
    request = dict(model="krea-2", sources=[dict(path=p, weight=w) for p, w in zip(paths, weights)], output=out)
    scores = merge(request)["scores"]
    assert min(scores["block_retention"]) > 1-1e-12
    assert scores["projections"] == 2
    state = load_file(str(out))
    for name in truth:
        a = state["transformer." + name + ".lora_A.weight"]
        b = state["transformer." + name + ".lora_B.weight"]
        torch.testing.assert_close(b.double() @ a.double(), truth[name], atol=1e-6, rtol=1e-6)
    with safe_open(str(out), framework="pt") as handle:
        meta = json.loads(handle.metadata()["lora_adapter_metadata"])
    assert meta["transformer.r"] == meta["transformer.lora_alpha"] == 31
    assert meta["transformer.rank_pattern"] == meta["transformer.alpha_pattern"] == {"to_v": 24}


def test_comfy_convolution_applies_alpha_and_strong_signed_cancellation(tmp_path):
    import torch.nn.functional as F
    inputs = torch.randn(1, 4, 13, 13)
    expected = 0.
    sources = []
    for i, (r, w) in enumerate([(4, -2), (7, .75)]):
        path = str(tmp_path / f"{i}.safetensors")
        a, b = torch.randn(r, 4, 3, 3), torch.randn(8, r, 1, 1)
        save_file({"lora_unet_test.lora_down.weight": a, "lora_unet_test.lora_up.weight": b,
                   "lora_unet_test.alpha": torch.tensor(3.)}, path)
        sources.append(dict(path=path, weight=w))
        expected = expected + F.conv2d(F.conv2d(inputs, a), b) * (3*w/r)
    out = str(tmp_path / "out.safetensors")
    score = merge(dict(model="pony-xl", output=out, sources=sources))["scores"]
    state = load_file(out)
    assert state["lora_unet_test.alpha"].item() == 11
    actual = F.conv2d(F.conv2d(inputs, state["lora_unet_test.lora_down.weight"]), state["lora_unet_test.lora_up.weight"])
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
    assert score["ensemble_retention"] > 1-1e-12


def test_refuses_nonlinear_or_nonfinite_inputs(tmp_path):
    p = str(tmp_path / "fake.safetensors")
    save_file({"particles": torch.zeros(2,4)}, p)
    with pytest.raises(ValueError, match="ordinary LoRA"):
        merge(dict(model="krea-2", output=tmp_path / "out", sources=[dict(path=p, weight=1)]*2))
    with pytest.raises(ValueError, match="finite"):
        concat_factors([(torch.zeros(3,1), torch.full((2,3), float("nan")), 1.)])
