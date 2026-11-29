import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from particle_slider_merging.native import open_raw_union, raw_identity
from particle_slider_merging.union import file_hash, write_union


def test_native_union_validates_every_leaf_and_retries_failed_teardown(tmp_path, monkeypatch):
    # Exercise the companion boundary without installing a training runtime.
    calls = []
    runtime = ModuleType("particle_sliders.inference")
    runtime.read_inference = lambda path: torch.load(path, weights_only=True)
    runtime.InferenceSpec = dict
    runtime.inference_backend = lambda name: None
    def open_inference(packet, **kwargs):
        calls.append("open")
        return SimpleNamespace(binding=SimpleNamespace(), manifest={"sha256":packet["sha256"]},
                               close=lambda:calls.append("close"))
    runtime.open_inference = open_inference
    monkeypatch.setitem(sys.modules,"particle_sliders",ModuleType("particle_sliders"))
    monkeypatch.setitem(sys.modules,runtime.__name__,runtime)
    spec = {"backend":"audio", "capabilities":{"generator_arm":"routed_particle_gan"},
            "identity":{"network_schema":{"weights.0":[[2],"torch.float32"]}}}
    paths = []
    for i in range(2):
        path = tmp_path / f"raw-{i}.pt"
        packet = dict(specification=spec, origin={"generator_arm":"routed_particle_gan"},
                      network={"weights.0":torch.tensor([2.,3.])+i},sha256=f"{i:064x}")
        torch.save(packet,path)
        paths.append(path)
    def output(name):
        out = tmp_path / name
        write_union({"model":"studio-audio", "output":str(out), "sources":[
            {"path":str(p),"weight":w} for p,w in zip(paths,(1.,-.4),strict=True)]},
            validate=lambda p,m:raw_identity(p,("audio",)))
        return out
    out = output("ok.safetensors")
    def install(session, packets, weights):
        assert weights == [1.,-.4]
        assert torch.equal(packets[1]["network"]["weights.0"],torch.tensor([3.,4.]))
        def teardown():
            if "retry" not in calls:
                calls.append("retry")
                raise RuntimeError("temporarily busy")
            calls.append("restored")
        return teardown
    session = open_raw_union(out,model="studio-audio",backend_names=("audio",),install=install)
    assert session.manifest["sha256"] == file_hash(out)
    with pytest.raises(RuntimeError,match="temporarily busy"):
        session.close()
    assert calls == ["open","retry"]
    session.close()
    assert calls == ["open","retry","restored","close"]
    packet["network"]["weights.0"][1] = float("nan")
    torch.save(packet,paths[1])
    with pytest.raises(ValueError,match="nonfinite"):
        output("bad.safetensors")
