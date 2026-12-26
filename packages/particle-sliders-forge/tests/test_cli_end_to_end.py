"""End-to-end CLI tests covering all 20 top-level commands."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from particle_sliders_forge.cli import COMMAND_HANDLERS, main
from particle_sliders_forge.schemas import format_sha256, sha256_canonical


def _run_cli(argv: list[str], capsys) -> tuple[int, dict]:
    rc = main(argv)
    out = capsys.readouterr().out.strip()
    return rc, json.loads(out)


def test_all_20_cli_commands_registered() -> None:
    expected = {
        "recall",
        "board",
        "capabilities",
        "alignment",
        "validate",
        "probe",
        "study",
        "propose",
        "approve",
        "plan",
        "run",
        "drain",
        "budget",
        "resettlement",
        "readout",
        "promote",
        "compile",
        "artifacts",
        "intake",
        "publish",
    }
    assert set(COMMAND_HANDLERS) == expected
    assert len(COMMAND_HANDLERS) == 20


def test_cli_end_to_end_workflow(temp_forge_repo: Path, tmp_path: Path, capsys) -> None:
    rr = str(temp_forge_repo)

    # 1-5: Orient & Validate
    rc, data = _run_cli(["--repo-root", rr, "validate", "--strict", "--bloat-check"], capsys)
    assert rc == 0 and data["ok"] is True

    rc, data = _run_cli(["--repo-root", rr, "alignment", "--require-witness", "--check-files"], capsys)
    assert rc == 0 and data["ok"] is True

    rc, data = _run_cli(["--repo-root", rr, "compile", "--check"], capsys)
    assert rc == 0 and data["ok"] is True

    rc, data = _run_cli(["--repo-root", rr, "recall", "--query", "joint2", "--no-write-index"], capsys)
    assert rc == 0 and data["exact_records"] >= 1

    rc, data = _run_cli(["--repo-root", rr, "board", "--track", "core_architecture"], capsys)
    assert rc == 0 and len(data["boards"]) == 1

    rc, data = _run_cli(["--repo-root", rr, "capabilities", "--blind-spots-only"], capsys)
    assert rc == 0 and data["active_suite_blind_spot_count"] == 1

    # 6-9: Explore & Propose
    probe_out = tmp_path / "probe_receipt.json"
    rc, data = _run_cli(
        [
            "--repo-root", rr,
            "probe",
            "--probe", "probe_targets_fg_matte",
            "--candidate", "cand_fg_045",
            "--override", "targets.bg_floor=0.45",
            "--out", str(probe_out),
        ],
        capsys,
    )
    assert rc == 0 and probe_out.is_file()

    rc, data = _run_cli(
        [
            "--repo-root", rr,
            "study", "new",
            "--id", "st_cli_demo",
            "--track", "slider_seat",
            "--candidate", "cand_fg_045",
            "--control", "particle-joint2-r16-v1",
            "--probes", "probe_targets_fg_matte",
            "--seeds", "0", "1", "2",
        ],
        capsys,
    )
    assert rc == 0
    rc, data = _run_cli(["--repo-root", rr, "study", "inspect", "--id", "st_cli_demo"], capsys)
    assert rc == 0 and data["study_id"] == "st_cli_demo"

    toy_sha = format_sha256(sha256_canonical({"toy": "demo"}))
    rc, data = _run_cli(
        [
            "--repo-root", rr,
            "propose",
            "--id", "prop_cli_1",
            "--title", "Wire fg matte floor",
            "--theory", "th_foreground_matte_capacity_tradeoff",
            "--capability", "cap_foreground_target_recovery",
            "--track", "slider_seat",
            "--seat", "targets",
            "--toy-sha", toy_sha,
        ],
        capsys,
    )
    assert rc == 0
    rc, data = _run_cli(["--repo-root", rr, "approve", "prop_cli_1", "--by", "mikkel"], capsys)
    assert rc == 0 and data["approved_count"] == 1

    # 10-14: Plan, Run (CPU + Colab), Drain, Budget, Resettlement
    rc, data = _run_cli(
        [
            "--repo-root", rr,
            "plan",
            "--study", "st_cli_demo",
            "--candidate", "cand_fg_045",
            "--judge-id", "openai:gpt-4.1-mini",
        ],
        capsys,
    )
    assert rc == 0 and len(data["nodes"]) == 8

    lease_dir = str(tmp_path / "leases")
    rc, data = _run_cli(
        [
            "--repo-root", rr,
            "run",
            "--job-id", "cli_cpu_job",
            "--lease-dir", lease_dir,
            "--runtime-python", sys.executable,
            "--", "-c", "print('OK')",
        ],
        capsys,
    )
    assert rc == 0 and data["exec_status"] == "completed"

    rc, data = _run_cli(
        [
            "--repo-root", rr,
            "run",
            "--job-id", "cli_colab_job",
            "--backend", "colab",
            "--vram-gib", "16",
            "--lease-dir", lease_dir,
            "--", "-c", "print('COLAB')",
        ],
        capsys,
    )
    assert rc == 0 and data["dispatch"]["gpu"] == "L4"

    rc, data = _run_cli(["--repo-root", rr, "drain", "--lease-dir", lease_dir], capsys)
    assert rc == 0

    ledger_path = str(tmp_path / "ledger.json")
    rc, _ = _run_cli(["budget", "--ledger", ledger_path, "init", "--scope", "test", "--usd-limit", "2.0", "--max-judge-calls", "50"], capsys)
    assert rc == 0
    rc, res_data = _run_cli(["budget", "--ledger", ledger_path, "reserve", "--study", "st1", "--tier", "J1_micro_vlm", "--usd-max", "0.5", "--calls-max", "10"], capsys)
    assert rc == 0
    rc, _ = _run_cli(["budget", "--ledger", ledger_path, "reconcile", "--reservation-id", res_data["reservation_id"], "--usd-actual", "0.2", "--calls-actual", "4"], capsys)
    assert rc == 0
    rc, st_data = _run_cli(["budget", "--ledger", ledger_path, "status"], capsys)
    assert rc == 0 and st_data["accounting"]["usd_spent"] == 0.2

    rc, data = _run_cli(["--repo-root", rr, "resettlement"], capsys)
    assert rc == 0 and data["current_particlegan"]["version"] == "0.20.1"
    assert data["stale_count"] == 17 and data["fresh_count"] == 0
    assert any(r["readout_id"] == "rd_paired_lb_pg019_l4_settle" for r in data["stale_readouts"])

    # 15-19: Readout, Promote --preflight, Artifacts, Intake
    rd_out = tmp_path / "rd_cli.json"
    rc, _ = _run_cli(
        [
            "--repo-root", rr,
            "readout",
            "--id", "rd_cli_1",
            "--receipts", str(probe_out),
            "--modality", "image",
            "--concept", "fg-matte",
            "--out", str(rd_out),
        ],
        capsys,
    )
    assert rc == 0 and rd_out.is_file()

    rc, data = _run_cli(["--repo-root", rr, "promote", "--readout", str(rd_out), "--preflight"], capsys)
    assert rc == 1 and data["preflight"]["eligible"] is False  # only 1 discovery seed

    cas_dir = str(tmp_path / "cas")
    blob = tmp_path / "b.bin"
    blob.write_bytes(b"hello-cas")
    rc, put_data = _run_cli(["artifacts", "--cas-root", cas_dir, "put", str(blob)], capsys)
    assert rc == 0
    rc, ins_data = _run_cli(["artifacts", "--cas-root", cas_dir, "inspect", put_data["sha256"]], capsys)
    assert rc == 0 and ins_data["status"] == "PRESENT"
    rc, hyd_data = _run_cli(["artifacts", "--cas-root", cas_dir, "hydrate", put_data["sha256"], "--dest", str(tmp_path / "out_b.bin")], capsys)
    assert rc == 0 and (tmp_path / "out_b.bin").read_bytes() == b"hello-cas"

    rc, data = _run_cli(["--repo-root", rr, "intake", "check", "--target", "develop"], capsys)
    assert rc == 0 and data["ok"] is True

    # 20: Publish --dry-run (pure offline staging)
    pub_stage = tmp_path / "hf_stage"
    rc, pub_data = _run_cli(
        ["--repo-root", rr, "publish", "--dry-run", "--staging-dir", str(pub_stage), "--no-include-cas"],
        capsys,
    )
    assert rc == 0 and pub_data["schema"] == "psf-publication-v1" and pub_data["dry_run"] is True
    assert (pub_stage / "data" / "leaderboard.json").is_file()
    assert (pub_stage / "README.md").is_file()
