"""Exercise the training-to-delivery boundary through the installed wheel."""

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from particle_sliders.export_receipt import receipt_path
from particle_sliders.export_v2 import (
    EXPORT_V2, RAW, example_weights, export_weights, verify_receipt, write_receipt,
)
from particle_sliders.isolation import CalibrationConfig, CalibrationExample, extract_up_sites


class CoupledAdapter(nn.Module):
    """Two-channel response. A wanted first-channel edit leaks into channel two."""

    def __init__(self, leak=1):
        super().__init__()
        self.down = nn.Linear(2, 2, bias=False)
        self.up = nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.down.weight.copy_(torch.eye(2))
            self.up.weight.copy_(torch.tensor([[1., 0.], [float(leak), 1.]]))
        self.up.requires_grad_(False)
        self.down.eval()
        self.register_buffer("calls", torch.zeros(()), persistent=False)

    def forward(self, x):
        self.calls.add_(1)
        torch.rand(1)
        return self.up(self.down(x))


def game(n=8, *, ndim=2, leak=1):
    adapter = CoupledAdapter(leak)
    rows = []
    for i in range(n):
        goal = torch.tensor([float(i + 1), 0.]).reshape(*([1] * (ndim - 1)), 2)
        rows.append(SimpleNamespace(target=goal, neutral=torch.zeros_like(goal), prompt_id=f"prompt {i // 2}"))
    return SimpleNamespace(network=adapter, rows=rows, completed_steps=3,
                           backend=SimpleNamespace(generated=lambda row: adapter(row.target)))


def examples(g):
    return [CalibrationExample(r.prompt_id, r.neutral, r.target, lambda row=r: g.backend.generated(row))
            for r in g.rows]


@pytest.mark.parametrize("ndim", [2, 3, 4, 5])
def test_fresh_weights_improve_leak_and_restore_exact_resume_state(ndim):
    g = game(ndim=ndim)
    a = g.network
    a.up.weight.grad = torch.full_like(a.up.weight, 7)
    before = deepcopy(a.state_dict())
    rng = torch.random.get_rng_state()
    active = []

    @contextmanager
    def observing():
        active.append("started")
        try:
            yield
        finally:
            active.append("finished")

    with torch.no_grad(), export_weights(g, observation=observing) as info:
        assert not torch.is_grad_enabled()
        assert active == ["started"] and not a.training and not a.down.training
        assert info["policy"] == EXPORT_V2 and info["status"] == "calibrated"
        assert info["report"]["num_groups"] == 3 and info["report"]["num_examples"] == 6
        assert info["validation_groups"] == 1 and info["validation_examples"] == 2
        assert "prompt" not in json.dumps(info, allow_nan=False)
        assert torch.equal(a.down.weight, before["down.weight"])
        delivery = a.up.weight.detach().clone()
        y = a(g.rows[0].target).flatten()
        assert y[0] >= 0.95 and y[1].abs() < 0.9

    assert active == ["started", "finished"]
    assert a.training and not a.down.training and a.up.training
    assert not a.up.weight.requires_grad and a.calls.item() == 0
    assert torch.all(a.up.weight.grad == 7)
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert g.completed_steps == 3
    for name, value in a.state_dict().items():
        assert torch.equal(value, before[name])
    with example_weights(a, examples(g)) as again:
        assert info == again
        assert torch.equal(a.up.weight, delivery)


def test_group_folds_and_held_examples_are_disjoint_and_bounded():
    g = game(41)
    touched = []

    def group(i, row):
        touched.append(i)
        return i % 3

    with export_weights(g, max_examples=7, groups=group) as proof:
        assert touched == [0, 6, 13, 20, 26, 33, 40]
        assert proof["report"]["num_groups"] == 2
        assert proof["validation_groups"] == 1
        assert proof["report"]["num_examples"] + proof["validation_examples"] == 7

    with pytest.raises(ValueError, match="group per training row"), export_weights(g, groups=["a"]):
        pass
    with pytest.raises(ValueError, match="overlap"), example_weights(
            g.network, examples(g)[:2], validation=examples(g)[1:]):
        pass
    with pytest.raises(ValueError, match="max_examples"), export_weights(g, max_examples=True):
        pass


def test_two_groups_and_one_prompt_do_not_claim_unseen_validation():
    g = game(4)
    with export_weights(g) as proof:
        assert proof["report"]["cv_relative_mse"] is not None
        assert proof["validation_groups"] == 0
    for i, row in enumerate(g.rows):
        row.row = SimpleNamespace(neutral_ids=[5, 7, i], history_tokens=1)
    with export_weights(g) as proof:
        assert proof["report"]["num_groups"] == 1
        assert proof["report"]["cv_relative_mse"] is None
        assert proof["validation_groups"] == 0
    for i, row in enumerate(g.rows):
        row.row = SimpleNamespace(neutral={"tokens": [torch.tensor([i // 2], dtype=torch.bfloat16)]})
    with export_weights(g) as proof:
        assert proof["report"]["num_groups"] == 2
    with example_weights(g.network, examples(g), validation=[]) as proof:
        assert not proof["validation_examples"]


def test_explicit_validation_and_native_observation():
    g = game(8)
    e = examples(g)
    with example_weights(g.network, e[:4], validation=e[4:],
                         config=CalibrationConfig(damp_candidates=(0., .5))) as proof:
        assert proof["validation_groups"] == proof["report"]["num_groups"] == 2
        assert proof["report"]["damp_scale"] == .5
    with pytest.raises(ValueError, match="matching floating"), example_weights(
            g.network, e[:4], validation=[replace(e[-1], target=torch.zeros(1))]):
        pass


def test_identity_is_explicit_and_different_from_raw(tmp_path):
    g = game(leak=0)
    before = g.network.up.weight.clone()
    path = tmp_path / "native.pt"
    with export_weights(g) as proof:
        assert proof["policy"] == EXPORT_V2 and proof["status"] == "identity"
        assert proof["reason"] == proof["report"]["fallback"] == "identity"
        assert torch.equal(g.network.up.weight, before)
        torch.save(g.network.state_dict(), path)
    assert write_receipt(path, proof) == verify_receipt(path)
    with example_weights(None, [], policy=RAW) as raw:
        assert raw["status"] == RAW and raw["report"] is None
    assert write_receipt(path, raw) == verify_receipt(path, policy=RAW)
    with pytest.raises(ValueError):
        verify_receipt(path)


def test_invalid_update_or_policy_never_downgrades_to_raw():
    g = game()
    with pytest.raises(ValueError, match="policy"), export_weights(g, policy="v2"):
        pass
    g.completed_steps = 0
    with pytest.raises(ValueError, match="completed"), export_weights(g):
        pass
    g.completed_steps = 1
    g._failed = True
    with pytest.raises(RuntimeError, match="failed training"), export_weights(g):
        pass
    g._failed = False
    with torch.inference_mode(), pytest.raises(RuntimeError, match="inference_mode"), export_weights(g):
        pass
    with pytest.raises(RuntimeError, match="zero sensitivity"), export_weights(
            g, predict=lambda r: g.network(r.target) * 0):
        pass
    with pytest.raises(ValueError, match="Non-finite"), export_weights(
            g, predict=lambda r: g.network(r.target) * float("nan")):
        pass
    g.rows[0].target.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"), export_weights(g):
        pass


def test_rollback_on_prediction_writer_and_nested_delivery_failures():
    g = game()
    before = deepcopy(g.network.state_dict())

    def broken(row):
        g.network(row.target)
        raise RuntimeError("provider failed")

    with pytest.raises(RuntimeError, match="provider failed"), export_weights(g, predict=broken):
        pass
    with pytest.raises(OSError, match="writer"), export_weights(g):
        with pytest.raises(RuntimeError, match="Nested"), export_weights(g):
            pass
        with pytest.raises(RuntimeError, match="Nested"), export_weights(g, policy=RAW):
            pass
        g.network.down.weight.fill_(0)
        raise OSError("writer")
    for name, value in g.network.state_dict().items():
        assert torch.equal(value, before[name])
    assert not g.network.up.weight.requires_grad and g.network.calls.item() == 0
    with export_weights(g) as proof:
        assert proof["status"] == "calibrated"


def test_named_container_owns_only_the_selected_output_sites():
    g = game()
    named = nn.Module()
    named.names = ("base.lora_A.fit.weight", "base.lora_B.fit.weight")
    named.weights = nn.ParameterList([g.network.down.weight, g.network.up.weight])
    before = g.network.down.weight.detach().clone()
    with export_weights(g, adapter=named) as proof:
        assert proof["report"]["num_sites"] == 1
        assert proof["status"] == "calibrated"
        assert torch.equal(g.network.down.weight, before)
    other = extract_up_sites(game().network)
    with pytest.raises(ValueError, match="not owned"), export_weights(g, sites=other):
        pass
    with pytest.raises(ValueError, match="Duplicate"), export_weights(g, sites=other + other):
        pass


def test_bound_receipt_rejects_modified_weights_and_malformed_reports(tmp_path):
    g = game()
    path = tmp_path / "teacher.bin"
    with export_weights(g) as receipt:
        path.write_bytes(b"native bytes")
    record = write_receipt(path, dict(receipt, training_sha256="a" * 64))
    assert verify_receipt(path) == record
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_receipt(path)
    path.write_bytes(b"native bytes")
    for field, key, value in (
        ("report", "num_sites", True), ("report", "alpha", .1234), ("report", "damp_scale", 0),
        ("report", "fallback", "identity"), ("report", "validation_gain_ratio", 0),
        ("report", "cv_relative_mse", float("nan")), ("report", "rms_step", -1),
        ("config", "basis", "other"), ("config", "folds", 0), ("config", "alphas", []),
        (None, "status", RAW), (None, "validation_groups", -1), (None, "schema", "unknown"),
        (None, "report", {"fallback": None}),
    ):
        changed = deepcopy(record)
        (changed[field] if field else changed)[key] = value
        receipt_path(path).write_text(json.dumps(changed))
        with pytest.raises(ValueError):
            verify_receipt(path)
    receipt_path(path).unlink()
    with pytest.raises(FileNotFoundError):
        verify_receipt(path)


def test_rounded_away_half_precision_correction_is_identity():
    g = game(4)
    g.network.half()
    for row in g.rows:
        row.neutral = row.neutral.half()
        row.target = row.target.half()
    before = g.network.up.weight.clone()
    with export_weights(g, config=CalibrationConfig(max_rms=1e-10)) as info:
        assert info["status"] == "identity" and info["report"]["damp_scale"] == 0
        assert torch.equal(g.network.up.weight, before)


@pytest.mark.parametrize("container", ["module", "flat", "property", "mixed"])
def test_graph_output_in_wrappers_and_registered_containers(container):
    from contextlib import nullcontext
    from particle_sliders.backends import AdapterParameters

    g = game()
    original = g.network.requires_grad_(True)
    host = nn.Module()
    host.graph = nn.Module()
    host.graph.nodes = nn.ModuleDict({"n_down": original.down, "n_up": original.up})
    if container == "property":
        host.lora_down = original.down
        host.lora_up = original.up
    if container == "mixed":
        host.other = CoupledAdapter().requires_grad_(True)
    if container in ("flat", "mixed"):
        named = [(f"adapters.2.{k}", p) for k, p in host.named_parameters()]
        host = AdapterParameters(named, lambda _: nullcontext())
    metadata = getattr(host, "names", None)
    down = original.down.weight.detach().clone()
    up = original.up.weight.detach().clone()
    with export_weights(g, adapter=host) as receipt:
        assert receipt["status"] == "calibrated"
        assert receipt["report"]["num_sites"] == (2 if container == "mixed" else 1)
        assert not torch.equal(original.up.weight, up)
        assert torch.equal(original.down.weight, down)
    assert torch.equal(original.up.weight, up)
    assert getattr(host, "names", None) == metadata


@pytest.mark.parametrize("case", ["missing", "rank", "alias", "orphan", "notgraph", "duplicate"])
def test_graph_sites_reject_unsafe_or_unrelated_nodes(case):
    g = game()
    up = g.network.up.weight
    down = g.network.down.weight
    named = nn.Module()
    prefix = "readout.graph.nodes."
    named.names = [prefix + "n_up.weight", prefix + "n_down.weight"]
    if case == "missing":
        named.names[1] = "other.graph.nodes.n_down.weight"
    elif case == "rank":
        down = nn.Parameter(torch.randn(4, 2))
    elif case == "alias":
        down = nn.Parameter(up.detach())
    elif case == "orphan":
        named.names[0] = "n_up.weight"
    elif case == "notgraph":
        named.names[0] = "readout.othergraph.nodes.n_up.weight"
    elif case == "duplicate":
        named.names[1] = named.names[0]
    named.weights = nn.ParameterList([up, down])
    with pytest.raises(ValueError, match=r"projection|Duplicate"), export_weights(g, adapter=named):
        pass
