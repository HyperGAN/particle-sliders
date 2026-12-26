"""The paired-stamp registry returns the existing core objects and draws RNG exactly as before."""
from types import SimpleNamespace

import pytest
import torch
from particle_sliders import anima_v2, joint2
from particle_sliders.anima_v2_game import AnimaV2Game
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.paired_profiles import (
    ARCHIVED,
    FRESH,
    PROFILES,
    paired_conditions,
    paired_profile,
    resume_backend,
    seeded,
)


def test_registry_names_the_two_stamps():
    assert (FRESH, ARCHIVED) == ("particle-joint2-r16-v1", "anima-2b-v2")
    assert set(PROFILES) == {FRESH, ARCHIVED}
    assert paired_profile() is PROFILES[FRESH]
    fresh, archived = paired_profile(FRESH), paired_profile(ARCHIVED)
    assert (fresh.game, archived.game) == (Joint2Game, AnimaV2Game)
    assert fresh.geometry() == joint2.geometry() and archived.geometry() == anima_v2.geometry()
    assert type(fresh.critic(3)) is joint2.JointComparatorCritic
    assert type(archived.critic(3)) is anima_v2.PairedFormCritic
    with pytest.raises(ValueError, match="Unknown paired formulation"):
        paired_profile("particle-joint-1600-v1")


@pytest.mark.parametrize("name", [FRESH, ARCHIVED])
def test_bank_and_branches_match_direct_construction(name):
    profile = paired_profile(name)
    with seeded(5):
        particles, net = profile.bank()
        branch = profile.new_branch(6, 5, net)
    with seeded(5):
        expected = profile.module.shared_particles()
        expected_net = joint2.shared_net() if profile.shared_net else None
        args = (expected_net,) if profile.shared_net else ()
        expected_branch = profile.branch(6, 5, *args)
    assert torch.equal(particles, expected)
    assert (net is None) == (expected_net is None)
    if net is not None:
        assert all(torch.equal(a, b) for a, b in zip(net.state_dict().values(), expected_net.state_dict().values()))
    assert all(torch.equal(a, b) for a, b in zip(branch.state_dict().values(), expected_branch.state_dict().values()))
    with pytest.raises(ValueError, match="shared net"):
        profile.new_branch(6, 5, None if profile.shared_net else joint2.shared_net())


def test_seeded_restores_the_callers_stream():
    torch.manual_seed(11)
    before = torch.rand(3)
    torch.manual_seed(11)
    with seeded(0):
        torch.rand(100)
    assert torch.equal(torch.rand(3), before)


def test_paired_conditions_equals_per_row_packing():
    rows = [SimpleNamespace(target=torch.randn(1, 3, 2, 2), neutral=torch.randn(1, 3, 2, 2)) for _ in range(3)]
    expected = torch.cat([anima_v2.pair_condition(r.target, r.neutral) for r in rows])
    assert torch.equal(paired_conditions(rows), expected)
    assert torch.equal(paired_conditions(iter(rows)), expected)
    with pytest.raises(ValueError):
        paired_conditions([])


def test_resume_backend_follows_the_full_unless_told_otherwise():
    backends = {FRESH: "x_joint2", ARCHIVED: "x_cycle28"}
    full = {"manifest": {"config": {"backend": "x_cycle28"}}}
    assert resume_backend(backends, {}) == "x_joint2"
    assert resume_backend(backends, {"formulation": ARCHIVED}) == "x_cycle28"
    assert resume_backend(backends, {}, resume=full) == "x_cycle28"
    assert resume_backend(backends, {"formulation": FRESH}, resume=full) == "x_joint2"
    assert resume_backend(backends, {}, resume={"manifest": {"config": {"backend": "other"}}}) == "x_joint2"
    with pytest.raises(ValueError):
        resume_backend(backends, {"formulation": "gmix"})


@pytest.mark.parametrize('name, old', [(FRESH, '0.17.0'), (ARCHIVED, '0.17.0'), (ARCHIVED, '0.16.2')])
def test_raw_release_and_trainer_are_bound_to_each_other(name, old):
    profile = paired_profile(name)
    current = profile.geometry()
    historical = dict(current, preset='unified_v17')
    historical_v20 = dict(current, preset='unified_v20')
    historical_v21 = dict(current, preset='unified_v21')
    assert current['preset'] == 'unified_v22'
    assert historical == profile.geometry(pg_version=old)
    assert historical_v20 == profile.geometry(pg_version='0.18.0')
    assert historical_v20 == profile.geometry(pg_version='0.18.1')
    assert historical_v21 == profile.geometry(pg_version='0.19.0')
    assert historical_v21 == profile.geometry(pg_version='0.19.1')
    assert profile.matches_raw_geometry(historical, pg_version=old)
    assert profile.matches_raw_geometry(historical_v20, pg_version='0.18.0')
    assert profile.matches_raw_geometry(historical_v20, pg_version='0.18.1')
    for release in ('0.19.0', '0.19.1'):
        assert profile.matches_raw_geometry(historical_v21, pg_version=release)
        assert not profile.matches_raw_geometry(current, pg_version=release)
        assert not profile.matches_raw_geometry(historical, pg_version=release)
        assert not profile.matches_raw_geometry(historical_v20, pg_version=release)
    for release in ('0.20.0', '0.20.1'):
        assert profile.matches_raw_geometry(current, pg_version=release)
        assert not profile.matches_raw_geometry(historical, pg_version=release)
        assert not profile.matches_raw_geometry(historical_v20, pg_version=release)
        assert not profile.matches_raw_geometry(historical_v21, pg_version=release)
    assert not profile.matches_raw_geometry(current, pg_version=old)
    assert not profile.matches_raw_geometry(current, pg_version='0.18.0')
    assert not profile.matches_raw_geometry(current, pg_version='0.18.1')
    assert not profile.matches_raw_geometry(historical, pg_version='0.18.0')
    assert not profile.matches_raw_geometry(historical, pg_version='0.18.1')
    assert not profile.matches_raw_geometry(current, pg_version=None)
    assert not profile.matches_raw_geometry(current, pg_version='9.9.9')
    assert profile.matches_raw_geometry(historical)
    assert profile.matches_raw_geometry(historical_v20)
    assert profile.matches_raw_geometry(historical_v21)
    assert not profile.matches_raw_geometry(dict(historical, sigma=42))
    with pytest.raises(ValueError, match='Unsupported'):
        profile.geometry(pg_version='9.9.9')


@pytest.mark.parametrize("name, old", [(FRESH, "0.17.0"), (ARCHIVED, "0.16.2"), (ARCHIVED, "0.17.0")])
def test_audio_raw_preserves_release_and_rejects_mixed_stamps(tmp_path, name, old):
    import json
    from safetensors.torch import save_file
    from particle_sliders import anima_v2_audio, joint2_audio

    audio = joint2_audio if name == FRESH else anima_v2_audio
    path = tmp_path / "adapter.safetensors"

    def write(version, preset):
        geometry = dict(paired_profile(name).geometry(), preset=preset)
        record = dict(format=audio.FORMAT, pg_version=version, formulation=geometry)
        save_file({"x": torch.ones(1)}, str(path), metadata={"audio_slider": json.dumps(record)})
        return record

    for version, preset in [(old, "unified_v17"), ("0.18.0", "unified_v20"), ("0.18.1", "unified_v20"), ("0.19.0", "unified_v21"), ("0.19.1", "unified_v21"), ("0.20.0", "unified_v22"), ("0.20.1", "unified_v22")]:
        record = write(version, preset)
        assert audio.read_record(path) == record
    for version, preset in [(old, "unified_v20"), (old, "unified_v21"), (old, "unified_v22"), ("0.18.0", "unified_v17"), ("0.18.0", "unified_v21"), ("0.18.0", "unified_v22"), ("0.18.1", "unified_v17"), ("0.18.1", "unified_v21"), ("0.18.1", "unified_v22"), ("0.19.0", "unified_v20"), ("0.19.0", "unified_v22"), ("0.19.1", "unified_v20"), ("0.19.1", "unified_v22"), ("0.20.0", "unified_v21"), ("0.20.1", "unified_v21"), ("0.10.0", "unified_v17")]:
        write(version, preset)
        with pytest.raises(ValueError, match="Unsupported audio RAW"):
            audio.read_record(path)
