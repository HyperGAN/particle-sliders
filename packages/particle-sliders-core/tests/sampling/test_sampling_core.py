"""CPU checks for the shared sample + merge core, using the toy sampler."""
import io
import json
import warnings

import pytest

pytest.importorskip("safetensors")
pytest.importorskip("particle_slider_merging")

from particle_sliders.calibration import UncalibratedWarning
from particle_sliders.sampling import RequestError, SampleRequest, SliderRef, registry
from particle_sliders.sampling.cli import main as cli_main
from particle_sliders.sampling.hub import Hub
from particle_sliders.sampling.mcp import handle
from particle_sliders.sampling.rack import combine, item, open_rack
from particle_sliders.sampling.runner import Runner
from particle_sliders.sampling.testing import (TOY_MODEL, ToyMergeSampler, ToySampler,
                                               write_toy_adapter)


@pytest.fixture
def sliders(tmp_path):
    return {"a": write_toy_adapter(tmp_path / "a.safetensors", 1.0, alpha=2.0),
            "b": write_toy_adapter(tmp_path / "b.safetensors", 3.0, alpha=0.5),
            "legacy": write_toy_adapter(tmp_path / "legacy.safetensors", 5.0)}


@pytest.fixture
def runner(tmp_path):
    return Runner(ToySampler(), output_dir=tmp_path / "out")


def request(*sliders, seed=3, **kw):
    return {"schema": "particle-slider-sample-v1", "model": TOY_MODEL, "prompt": "a fox",
            "seed": seed, "sliders": list(sliders), **kw}


def value(receipt):
    return json.loads(open(receipt["output"]).read())["value"]


def test_slider_ref_shorthands():
    assert SliderRef.parse("sl_abc:0.8") == SliderRef("sl_abc", 0.8)
    assert SliderRef.parse({"slider": "x", "weight": -1}) == SliderRef("x", -1.0)
    assert SliderRef.parse(["x", 2]) == SliderRef("x", 2.0)
    assert SliderRef.parse("./plain").strength == 1.0
    with pytest.raises(RequestError):
        SampleRequest.from_json(request(seed=-1))


def test_strength_zero_is_exactly_the_base(runner, sliders):
    base = value(runner.sample(request(seed=3)))
    zero = runner.sample(request(f"{sliders['a']}:0", seed=3, output=str(runner.output_dir / "z.json")))
    assert value(zero) == base and zero["rack"] == []


def test_dose_is_strength_times_searched_alpha(runner, sliders):
    receipt = runner.sample(request(f"{sliders['a']}:0.5"))
    (leaf,) = receipt["rack"]
    assert leaf["alpha"] == 2.0 and leaf["dose"] == 1.0 and leaf["calibrated"]
    assert "path" not in leaf  # receipts name sliders by content


def test_legacy_adapter_serves_at_alpha_one_with_warning(runner, sliders):
    with pytest.warns(UncalibratedWarning):
        receipt = runner.sample(request(str(sliders["legacy"])))
    assert receipt["rack"][0]["alpha"] == 1.0 and not receipt["rack"][0]["calibrated"]


def test_repeated_slider_sums_and_cancelling_drops(tmp_path, sliders):
    items = [item(sliders["a"], 0.5), item(sliders["a"], 0.25), item(sliders["b"], 1), item(sliders["b"], -1)]
    (only,) = combine(items)
    assert only.strength == 0.75 and only.path == sliders["a"].resolve()


def test_exact_merge_renders_like_its_rack(runner, sliders):
    rack = runner.sample(request(f"{sliders['a']}:0.5", f"{sliders['b']}:-2", seed=9))
    merge = runner.merge([f"{sliders['a']}:0.5", f"{sliders['b']}:-2"])
    assert merge["mode"] == "exact" and merge["leaf_count"] == 2
    merged = runner.sample(request(f"{merge['output']}:1", seed=9, output=str(runner.output_dir / "m.json")))
    assert value(merged) == pytest.approx(value(rack))
    # Each leaf keeps its own alpha inside the merge.
    assert sorted(l["alpha"] for l in merged["rack"]) == [0.5, 2.0]


def test_merge_strength_scales_every_leaf(runner, sliders):
    merge = runner.merge([f"{sliders['a']}:1", f"{sliders['b']}:1"])
    half = runner.sample(request(f"{merge['output']}:0.5", seed=1))
    direct = runner.sample(request(f"{sliders['a']}:0.5", f"{sliders['b']}:0.5", seed=1,
                                   output=str(runner.output_dir / "d.json")))
    assert value(half) == pytest.approx(value(direct))


def test_merge_cache_reuses_identical_racks(runner, sliders):
    first = runner.merge([f"{sliders['a']}:1", f"{sliders['b']}:0.5"])
    second = runner.merge([f"{sliders['b']}:0.5", f"{sliders['a']}:1"])
    assert first["output"] == second["output"]


def test_merge_needs_two_active_sliders(runner, sliders):
    with pytest.raises(RequestError):
        runner.merge([f"{sliders['a']}:1", f"{sliders['b']}:0"])


@pytest.mark.filterwarnings("error::particle_sliders.calibration.UncalibratedWarning")
def test_single_adapter_product_merges_natively_first(tmp_path, sliders):
    runner = Runner(ToyMergeSampler(), output_dir=tmp_path / "out")
    receipt = runner.sample({**request(f"{sliders['a']}:1", f"{sliders['b']}:1"), "model": "toy-merge-1"})
    assert receipt["merge"]["mode"] == "native" and len(receipt["rack"]) == 1
    assert receipt["rack"][0]["strength"] == 1.0
    # Each leaf's alpha is applied when the single adapter is fitted: 1*2.0 and 1*0.5.
    assert [s["weight"] for s in receipt["merge"]["sources"]] == [2.0, 0.5]
    assert receipt["merge"]["alpha_applied"] is True


def test_output_is_never_overwritten(runner, sliders):
    path = str(runner.output_dir / "once.json")
    runner.sample(request(output=path))
    with pytest.raises(FileExistsError):
        runner.sample(request(output=path))


def test_same_request_runs_again_without_an_explicit_output(runner):
    first, second = runner.sample(request()), runner.sample(request())
    assert first["output"] != second["output"] and first["sha256"] == second["sha256"]


def test_merge_defaults_to_the_models_first_mode(tmp_path, sliders):
    runner = Runner(ToyMergeSampler(), output_dir=tmp_path / "out")
    runner.sampler.info = ToyMergeSampler.info.__class__(**{**ToyMergeSampler.info.__dict__,
                                                             "merge_modes": ("native",)})
    assert runner.merge([f"{sliders['a']}:1", f"{sliders['b']}:1"])["mode"] == "native"


@pytest.mark.filterwarnings("error::particle_sliders.calibration.UncalibratedWarning")
def test_provider_that_applies_alpha_gets_raw_strengths(tmp_path, sliders):
    sampler = ToyMergeSampler()
    sampler.merge_applies_alpha = True
    receipt = Runner(sampler, output_dir=tmp_path / "out").sample(
        {**request(f"{sliders['a']}:1", f"{sliders['b']}:1"), "model": "toy-merge-1"})
    assert [s["weight"] for s in receipt["merge"]["sources"]] == [1.0, 1.0]


def test_registered_class_with_its_own_load_method(tmp_path, monkeypatch):
    class Loady(ToySampler):
        def load(self):  # a product method, not an entry point
            raise AssertionError("must not be called by discovery")

    registry.register(TOY_MODEL, Loady)
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    assert isinstance(registry.open_sampler(TOY_MODEL), Loady)
    registry.register(TOY_MODEL, ToySampler)


def test_wrong_model_and_format_are_refused(runner):
    with pytest.raises(RequestError):
        runner.sample({**request(), "model": "other"})
    with pytest.raises(RequestError):
        runner.sample(request(options={"format": "png"}))


def test_registry_hub_cli_and_mcp(tmp_path, sliders, capsys, monkeypatch):
    registry.register(TOY_MODEL, ToySampler)
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    assert cli_main(["--output-dir", str(tmp_path / "o"), "describe", "toy"]) == 0  # alias
    assert json.loads(capsys.readouterr().out)["model"] == TOY_MODEL
    assert cli_main(["--output-dir", str(tmp_path / "o"), "describe", "missing"]) == 2
    assert "no sampler" in json.loads(capsys.readouterr().out)["error"]
    code = cli_main(["--output-dir", str(tmp_path / "o"), "sample", TOY_MODEL, "--prompt", "fox",
                     "--slider", f"{sliders['a']}:0.5", "--option", "steps=2"])
    receipt = json.loads(capsys.readouterr().out)
    assert code == 0 and receipt["options"] == {"steps": 2} and receipt["rack"][0]["dose"] == 1.0
    hub = Hub(output_dir=tmp_path / "o")
    listed = handle(hub, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {t["name"] for t in listed["result"]["tools"]} >= {"sample", "merge_sliders"}
    called = handle(hub, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
        "name": "sample", "arguments": {"model": TOY_MODEL, "prompt": "fox", "seed": 2}}})
    assert not called["result"].get("isError") and called["result"]["structuredContent"]["seed"] == 2
    bad = handle(hub, {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
        "name": "sample", "arguments": {"model": "missing", "prompt": "x"}}})
    assert bad["result"]["isError"]


def test_http_shell(tmp_path, sliders, monkeypatch):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from particle_sliders.sampling.http import make_handler

    registry.register(TOY_MODEL, ToySampler)
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    hub = Hub(output_dir=tmp_path / "o")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        body = json.dumps(request(f"{sliders['a']}:1", output="/etc/should-be-ignored")).encode()
        with urllib.request.urlopen(urllib.request.Request(base + "/sample", data=body,
                                    headers={"Content-Type": "application/json"})) as r:
            receipt = json.loads(r.read())
        assert receipt["output"].startswith(str(tmp_path / "o"))
        with urllib.request.urlopen(base + receipt["url"]) as r:
            assert json.loads(r.read())["value"] == receipt["toy_value"]
        with urllib.request.urlopen(base + "/samplers") as r:
            assert json.loads(r.read())["samplers"][0]["model"] == TOY_MODEL
    finally:
        server.shutdown()


def test_comfy_nodes_without_comfyui(tmp_path, sliders, monkeypatch):
    from particle_sliders.sampling import comfy

    registry.register(TOY_MODEL, ToySampler)
    monkeypatch.setattr(registry, "entry_points", lambda group: [])
    monkeypatch.setattr(comfy, "_hub", Hub(output_dir=tmp_path / "o"))
    (rack,) = comfy.ParticleSliderRack().add(TOY_MODEL, str(sliders["a"]), 0.5)
    (rack,) = comfy.ParticleSliderRack().add(TOY_MODEL, str(sliders["b"]), 1.0, rack)
    merged, path = comfy.ParticleSliderMerge().merge(rack, "exact")
    out, receipt = comfy.ParticleSliderSample().sample(merged, "fox", 4)
    direct, _ = comfy.ParticleSliderSample().sample(rack, "fox", 4)
    assert json.loads(open(out).read())["value"] == pytest.approx(json.loads(open(direct).read())["value"])
