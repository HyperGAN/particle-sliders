"""Tests for scheduler.py (kernel-FD leases, SIGUSR1 yield, Colab 2-GPU pool) and budget.py."""

from __future__ import annotations

import fcntl
import os
import sys
from pathlib import Path

import pytest

from particle_sliders_forge.budget import (
    BudgetExceededError,
    BudgetLedger,
    NanoGptJevJudgeSpec,
    OpenAILocalJudgeSpec,
    evaluate_judge_tier_gate,
)
from particle_sliders_forge.scheduler import (
    ColabBackendDispatcher,
    ColabPoolConfig,
    GpuLeasePool,
    LeaseError,
    ResourceAdmissionError,
    ResourceRequest,
    StageSupervisor,
    admit_resources,
    choose_colab_gpu,
    detect_host_ram_gib,
    parse_memory_md,
    read_proc_start_ticks,
    verify_lease_liveness,
)

from conftest import REPO_ROOT


def test_proc_ticks_memory_md_and_cgroup_ram_detection(tmp_path: Path) -> None:
    ticks = read_proc_start_ticks(os.getpid())
    assert ticks is not None and ticks > 0

    rows = parse_memory_md(REPO_ROOT / "MEMORY.md")
    assert len(rows) >= 2
    assert any(r["host_ram_gib"] == 1.0 for r in rows)

    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       33554432 kB\nMemAvailable:   16777216 kB\n", encoding="utf-8")
    cg2 = tmp_path / "cg2"
    cg2.mkdir()
    # Restrict cgroup v2 to 8 GiB total, 2 GiB used -> 6 GiB available (< 16 GiB meminfo)
    (cg2 / "memory.max").write_text(str(8 * 1024**3), encoding="utf-8")
    (cg2 / "memory.current").write_text(str(2 * 1024**3), encoding="utf-8")
    ram = detect_host_ram_gib(meminfo_path=meminfo, cgroup_v2_dir=cg2, cgroup_v1_dir=tmp_path / "none")
    assert ram["effective_available_gib"] == 6.0


def test_default_compute_policy_leaves_local_gpus_untouched_and_routes_colab(tmp_path: Path) -> None:
    # Default local_gpus_enabled=False refuses local GPU admission
    denied = admit_resources(ResourceRequest(gpus=(0,), vram_gib_per_gpu=8.0, host_ram_gib=4.0), available_ram_gib=64.0)
    assert denied.admitted is False
    assert "local_gpus_enabled=False" in denied.reason

    # Explicit opt-in admits when RAM and VRAM suffice
    ok = admit_resources(
        ResourceRequest(gpus=(1, 0), vram_gib_per_gpu=12.0, host_ram_gib=8.0),
        available_ram_gib=64.0,
        available_vram_gib={0: 24.0, 1: 24.0},
        local_gpus_enabled=True,
    )
    assert ok.admitted is True and ok.gpu_indices == (0, 1)

    # First-class 2-GPU Colab pool sizing and 2-slot cap
    assert choose_colab_gpu(10.0) == "T4"
    assert choose_colab_gpu(20.0) == "L4"
    assert choose_colab_gpu(32.0) == "A100"
    assert choose_colab_gpu(70.0) == "H100"
    with pytest.raises(ResourceAdmissionError):
        choose_colab_gpu(196.0)

    dispatcher = ColabBackendDispatcher(tmp_path / "leases", ColabPoolConfig(max_workers=2))
    with dispatcher.acquire_worker_slot() as s0:
        with dispatcher.acquire_worker_slot() as s1:
            assert {s0, s1} == {0, 1}
            with pytest.raises(LeaseError, match="Colab GPU worker slots busy"):
                with dispatcher.acquire_worker_slot():
                    pass

    sup = StageSupervisor(tmp_path / "sup_leases")
    assert sup.local_gpus_enabled is False
    # Refuses local GPU request by default
    with pytest.raises(LeaseError, match="local_gpus_enabled=False"):
        sup.run_isolated(job_id="bad_gpu", runtime_python=sys.executable, module_or_script_args=["-c", "pass"], cwd=tmp_path, gpu_indices=[0])

    # Colab dispatch succeeds cleanly without touching local GPUs
    colab_res = sup.run_isolated(
        job_id="colab_job",
        runtime_python=sys.executable,
        module_or_script_args=["-m", "particle_sliders_forge", "--help"],
        cwd=tmp_path,
        backend="colab",
        vram_gib_required=20.0,
    )
    assert colab_res["exec_status"] == "planned_colab_dispatch"
    assert colab_res["dispatch"]["gpu"] == "L4"
    assert colab_res["dispatch"]["max_workers"] == 2
    assert colab_res["dispatch"]["local_cuda_visible_devices"] == ""


def test_kernel_fd_lease_inheritance_and_sigusr1_clean_yield(tmp_path: Path) -> None:
    sup = StageSupervisor(tmp_path / "leases", nice_level=10)

    # Verify SLIDER_FORGE_LEASE_FD is inherited via pass_fds and CUDA_VISIBLE_DEVICES=""
    script = (
        "import os, fcntl; "
        "fd = int(os.environ['SLIDER_FORGE_LEASE_FD']); "
        "assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''; "
        "assert os.fstat(fd).st_ino > 0; "
        "print('INHERITED_OK', fd)"
    )
    res = sup.run_isolated(
        job_id="fd_check",
        runtime_python=sys.executable,
        module_or_script_args=["-c", script],
        cwd=tmp_path,
        max_seconds=30,
        preempt_lead_seconds=5,
    )
    assert res["exec_status"] == "completed"
    assert "INHERITED_OK" in res["stdout"]

    # Verify active kernel lease blocks duplicate job launch
    lease_path = tmp_path / "leases" / "job-dup.lease"
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lease_path), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        live = verify_lease_liveness(lease_path)
        assert live["alive"] is True and live["lock_held"] is True
        with pytest.raises(LeaseError):
            sup.run_isolated(job_id="dup", runtime_python=sys.executable, module_or_script_args=["-c", "pass"], cwd=tmp_path)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Verify ordered gpu0 -> gpu1 flock leasing (opt-in pool test without CUDA)
    pool = GpuLeasePool(tmp_path / "gpu_locks")
    with pool.acquire_ordered([1, 0]) as fds:
        assert len(fds) == 2
        with pytest.raises(LeaseError):
            with pool.acquire_ordered([0]):
                pass

    # Verify SIGUSR1 clean checkpoint yield on timeout
    yield_script = (
        "import signal, sys, time\n"
        "def on_usr1(_sig, _frm):\n"
        "    print('CHECKPOINT_FLUSHED', flush=True)\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGUSR1, on_usr1)\n"
        "time.sleep(10)\n"
    )
    preempt = sup.run_isolated(
        job_id="yield_test",
        runtime_python=sys.executable,
        module_or_script_args=["-c", yield_script],
        cwd=tmp_path,
        max_seconds=0.8,
        preempt_lead_seconds=0.5,
        use_nice=False,
    )
    assert preempt["preempted"] is True
    assert preempt["exec_status"] == "preempted"
    assert "CHECKPOINT_FLUSHED" in preempt["stdout"]


def test_budget_ledger_reservations_tiers_and_secret_safe_openai_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger = BudgetLedger(tmp_path / "budget.json")
    ledger.ensure_initialized(scope="modality:image:2026-W50", usd_limit=5.0, max_judge_calls=1000, gpu_seconds_limit=3600.0)

    r1 = ledger.reserve(study_id="st_1", tier="J1_micro_vlm", usd_max=3.0, calls_max=600)
    assert ledger.status()["remaining"]["usd"] == 2.0

    # Hard ceiling blocks over-reservation before any call is made
    with pytest.raises(BudgetExceededError):
        ledger.reserve(study_id="st_2", tier="J1_micro_vlm", usd_max=2.5, calls_max=100)

    # Reconcile actual spend releases unused headroom
    ledger.reconcile(r1["reservation_id"], usd_actual=1.25, calls_actual=250)
    st = ledger.status()
    assert st["accounting"]["usd_spent"] == 1.25
    assert st["accounting"]["usd_reserved"] == 0.0
    assert st["remaining"]["usd"] == 3.75

    # Double reconcile rejected
    with pytest.raises(ValueError, match="already terminal"):
        ledger.reconcile(r1["reservation_id"], usd_actual=0.1, calls_actual=10)

    # Tier funnel J0 -> J1 -> J2
    assert evaluate_judge_tier_gate(tier="J0_local", j0_passed=False)["admitted"] is True
    assert evaluate_judge_tier_gate(tier="J1_micro_vlm", j0_passed=False, fixtures_qualified=True)["admitted"] is False
    assert evaluate_judge_tier_gate(tier="J1_micro_vlm", j0_passed=True, fixtures_qualified=False)["admitted"] is False
    assert evaluate_judge_tier_gate(tier="J1_micro_vlm", j0_passed=True, fixtures_qualified=True)["admitted"] is True
    assert evaluate_judge_tier_gate(tier="J2_confirmatory", j0_passed=True, j1_passed=False, direct_confirmatory=True, fixtures_qualified=True, owner_approved=True)["admitted"] is True

    # OpenAI & NanoGPT cohort isolation + NEVER leaking fake key contents
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fake_secret = "sk-test-fake-do-not-leak-999999"
    fake_key_file = tmp_path / ".openai-key"
    fake_key_file.write_text(fake_secret + "\n", encoding="utf-8")

    openai_spec = OpenAILocalJudgeSpec(model="gpt-4.1-mini")
    jev_spec = NanoGptJevJudgeSpec()
    assert openai_spec.judge_id != jev_spec.judge_id
    status = openai_spec.key_source_status(key_path=fake_key_file)
    assert status["configured"] is True
    assert fake_secret not in str(status)
    assert fake_secret not in str(openai_spec.cohort_binding("sha256:" + "1" * 64))
    assert openai_spec.load_api_key(key_path=fake_key_file) == fake_secret
