"""Unit tests for P0.3 machine-checked formulation boundary in core & parameter_search."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch

from particle_sliders import engine
from particle_sliders.engine import (
    BOUNDARY_MODES,
    ConditionalParticleGAN,
    DEFAULT_PRESET,
    PG_SOURCE_PROFILE,
    PG_VERSION,
    is_upstream_locked_override,
)
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.parameter_search.backend import Parameter
from particle_sliders.parameter_search.fixture import FixtureBackend
from particle_sliders.parameter_search.runner import Run, plan, read_json, validated
from particle_sliders.parameter_search.space import Space, is_upstream_locked_field
from test_conditional_engine import Backend, Critic, Prepared, fixture as engine_fixture

REPO = Path(__file__).resolve().parents[3]


def _make_game(*, preset=DEFAULT_PRESET, overrides=None, boundary_mode="strict",
               ema_decay=None, pg_source_profile=PG_SOURCE_PROFILE,
               optimizer_dense_profile=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        backend = Backend()
        critic = Critic(200)
        generator = torch.Generator().manual_seed(77)
        rows = []
        for i in range(4):
            neutral = torch.randn((1, 2, 10, 10), generator=generator)
            row = dict(input=torch.randn(1, 2, generator=generator), sign=(-1.0 if i % 2 else 1.0))
            rows.append(Prepared(row, neutral + row["sign"] * 0.2, neutral))
        conditions = torch.tensor([[i, r.row["sign"], 500.0] for i, r in enumerate(rows)])
        return ConditionalParticleGAN(
            backend,
            rows,
            critic,
            conditions=conditions,
            particles=backend.network.particles,
            batch_size=2,
            total_steps=4,
            preset=preset,
            recipe_overrides=overrides,
            optimizer_dense_profile=optimizer_dense_profile,
            pg_source_profile=pg_source_profile,
            boundary_mode=boundary_mode,
            ema_decay=ema_decay,
        )


@pytest.mark.parametrize("bad_mode", ["relaxed", "permissive", "", None, 123])
def test_engine_rejects_unknown_boundary_mode(bad_mode):
    with pytest.raises(ValueError, match="boundary_mode"):
        _make_game(boundary_mode=bad_mode)


@pytest.mark.parametrize("bad_ema", [0.99, 0.5, 0.0, "0.99", True])
def test_engine_strict_enforces_ema_decay_none(bad_ema):
    with pytest.raises(ValueError, match="Weight EMA is disabled"):
        _make_game(ema_decay=bad_ema)


@pytest.mark.parametrize("locked_key,value", [
    ("regularizer.l2_alpha", 0.0),
    ("ema_decay", 0.99),
    ("optimizer_class", "SGD"),
    ("optimizer_family", "adam"),
    ("adversarial_loss", "hinge"),
    ("loss_type", "wasserstein"),
    ("b_cap", 2.0),
    ("gradient_penalty", 10.0),
    ("critic_formulation", "hinge"),
])
def test_engine_strict_rejects_upstream_locked_recipe_overrides(locked_key, value):
    assert is_upstream_locked_override(locked_key)
    with pytest.raises(ValueError, match="UPSTREAM_LOCKED|Weight EMA"):
        _make_game(overrides={locked_key: value})


def test_engine_strict_rejects_particlegan_version_profile_and_source_drift(monkeypatch):
    # Version drift fails closed in strict mode.
    monkeypatch.setattr(engine.training_backend, "version", lambda: "0.19.0")
    with pytest.raises(ValueError, match="strict boundary_mode requires pinned ParticleGAN"):
        _make_game(boundary_mode="strict")
    monkeypatch.undo()

    # Profile drift fails closed in strict mode.
    with pytest.raises(ValueError, match="strict boundary_mode requires pinned pg_source_profile"):
        _make_game(boundary_mode="strict", pg_source_profile="release-0.17.0")

    # Source hash drift fails closed in strict mode.
    monkeypatch.setattr(engine.training_backend, "sources_sha256", lambda: "0" * 64)
    with pytest.raises(ValueError, match="source drift against engine_release.json"):
        _make_game(boundary_mode="strict")
    monkeypatch.undo()

    # Unpinned preset fails closed in strict mode.
    with pytest.raises(ValueError, match="strict boundary_mode requires"):
        _make_game(boundary_mode="strict", preset="unified_v17")


def test_engine_upstream_settlement_permits_drift_and_isolates_cohorts(monkeypatch):
    strict_game = _make_game(boundary_mode="strict")
    assert strict_game.boundary_mode == "strict"
    assert strict_game.evidence_use == "production"
    assert strict_game.signature["boundary_mode"] == "strict"
    assert strict_game.signature["evidence_use"] == "production"

    # Upstream settlement mode permits non-pinned version, profile, sources, and preset.
    monkeypatch.setattr(engine.training_backend, "version", lambda: "0.19.0-rc1")
    monkeypatch.setattr(engine.training_backend, "sources_sha256", lambda: "a" * 64)
    settlement_game = _make_game(
        boundary_mode="upstream_settlement",
        preset="unified_v17",
        pg_source_profile="release-0.19.0-rc1",
    )
    assert settlement_game.boundary_mode == "upstream_settlement"
    assert settlement_game.evidence_use == "upstream_settlement"
    assert settlement_game.signature["boundary_mode"] == "upstream_settlement"
    assert settlement_game.signature["evidence_use"] == "upstream_settlement"
    assert settlement_game.signature["pg_version"] == "0.19.0-rc1"
    metrics = settlement_game.step()
    assert metrics["step"] == 1
    monkeypatch.undo()

    # Settlement checkpoint can NEVER alias a strict production game (or vice versa).
    settlement_same_preset = _make_game(boundary_mode="upstream_settlement", preset=DEFAULT_PRESET)
    settlement_same_preset.step()
    settlement_packet = settlement_same_preset.state_dict()
    with pytest.raises(ValueError, match="upstream_settlement"):
        strict_game.load_state_dict(settlement_packet)

    strict_game.step()
    with pytest.raises(ValueError, match="upstream_settlement"):
        settlement_same_preset.load_state_dict(strict_game.state_dict())


def test_joint2_game_supports_upstream_settlement_and_stamps_evidence_use(monkeypatch):
    from test_joint2 import fixture as joint2_fixture

    strict_game, _ = joint2_fixture()
    assert strict_game.signature["boundary_mode"] == "strict"
    assert strict_game.signature["evidence_use"] == "production"

    monkeypatch.setattr(engine.training_backend, "version", lambda: "0.19.0")
    monkeypatch.setattr(engine.training_backend, "sources_sha256", lambda: "b" * 64)
    # Also patch joint2_game.training_backend (same module object, verified via engine).
    with pytest.raises(ValueError, match="requires ParticleGAN"):
        joint2_fixture(boundary_mode="strict")

    settlement_game, _ = joint2_fixture(
        boundary_mode="upstream_settlement",
        preset="unified_v17",
        pg_source_profile="release-0.19.0",
    )
    assert settlement_game.signature["boundary_mode"] == "upstream_settlement"
    assert settlement_game.signature["evidence_use"] == "upstream_settlement"
    assert settlement_game.step()["step"] == 1


@pytest.mark.parametrize("filename", ["vector.json", "coupled.json"])
def test_example_parameter_search_configs_do_not_search_or_zero_regularizer(filename):
    path = REPO / "examples/parameter_search" / filename
    cfg = read_json(path)
    assert "regularizer.l2_alpha" not in cfg["space"]
    assert cfg["fixed"]["regularizer.l2_alpha"] > 0
    planned = plan(cfg)
    assert planned["candidates"]
    assert all(c["parameters"]["regularizer.l2_alpha"] == cfg["fixed"]["regularizer.l2_alpha"]
               for c in planned["candidates"])


def test_space_rejects_searching_upstream_locked_fields_in_strict_mode():
    backend = FixtureBackend("fixture-vector")
    cfg = read_json(REPO / "examples/parameter_search/vector.json")
    cap = backend.describe(cfg["backend_options"])

    # Attempting to search regularizer.l2_alpha in default strict mode fails closed.
    fixed = dict(cfg["fixed"])
    fixed.pop("regularizer.l2_alpha")
    search = dict(cfg["space"])
    search["regularizer.l2_alpha"] = {
        "low": 0.001,
        "high": 0.1,
        "scale": "log",
        "include_zero": True,
        "initial": 0.01,
    }
    with pytest.raises(ValueError, match="UPSTREAM_LOCKED"):
        Space(cap, fixed, search)

    # Explicit opt-in to upstream_settlement permits searching locked keys.
    settlement_space = Space(cap, fixed, search, boundary_mode="upstream_settlement")
    assert settlement_space.boundary_mode == "upstream_settlement"
    assert "regularizer.l2_alpha" in settlement_space.search

    # Unknown boundary_mode rejected.
    with pytest.raises(ValueError, match="boundary_mode"):
        Space(cap, cfg["fixed"], cfg["space"], boundary_mode="invalid")


@pytest.mark.parametrize("field_name", [
    "regularizer.l2_alpha",
    "regularizer.weight_decay",
    "ema_decay",
    "particlegan.ema_decay",
    "b_cap",
    "adversarial_loss",
    "optimizer_class",
    "optimizer.class",
    "loss.adversarial",
])
def test_upstream_locked_field_detector_catches_all_locked_keys(field_name):
    assert is_upstream_locked_field(field_name)


def test_runner_rejects_locked_search_in_strict_and_allows_upstream_settlement(tmp_path):
    cfg = read_json(REPO / "examples/parameter_search/vector.json")
    cfg["fixed"].pop("regularizer.l2_alpha")
    cfg["space"]["regularizer.l2_alpha"] = {
        "low": 0.001,
        "high": 0.1,
        "scale": "log",
        "include_zero": True,
        "initial": 0.01,
    }
    cfg["space"].pop("lr.particle")
    cfg["fixed"]["lr.particle"] = 0.1
    cfg["search"].update(initial_candidates=10, refinement_candidates=0, budgets=[2],
                         training_seeds=[7], confirmation_seeds=[17])

    with pytest.raises(ValueError, match="UPSTREAM_LOCKED"):
        validated(cfg)

    cfg["boundary_mode"] = "upstream_settlement"
    run = Run(cfg, tmp_path)
    with run.lock():
        report = run.execute()
    receipt = json.loads((tmp_path / "psf-receipt.json").read_text())
    assert receipt["schema"] == "psf-receipt-v1"
    assert receipt["track"] == "upstream_settlement"
    assert receipt["evidence_use"] == "upstream_settlement"
    assert report["nominations"]
