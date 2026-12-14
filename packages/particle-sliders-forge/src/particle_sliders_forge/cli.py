"""Cohesive 20-command CLI surface (`slider-forge` / `python -m particle_sliders_forge`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from .artifacts import ArtifactError, ArtifactStore
from .budget import BudgetLedger, new_budget_ledger_doc
from .capabilities import CapabilityRegistry, compute_capability_coverage
from .compiler import (
    compile_repo,
    create_study,
    detect_resettlement,
    load_repo_evidence,
    synthesize_readout,
    validate_repo,
)
from .dag import compute_scientific_source_sha256, plan_experiment_dag
from .hf_publish import DEFAULT_DATASET_REPO, DEFAULT_SPACE_REPO, publish_to_hf
from .probes import ProbeRegistry, check_alignment, run_stage_a_probe, verify_probe_witnesses
from .promotion import promote_readout
from .proposals import approve_proposals, check_intake, create_proposal
from .recall import recall_query
from .scheduler import StageSupervisor, fence_orphan_group, verify_lease_liveness
from .schemas import atomic_write_json, load_json_strict


def _parse_kv_overrides(items: Sequence[str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for raw in items:
        if "=" not in raw:
            raise ValueError(f"override must be key=value, got {raw!r}")
        k, v = raw.split("=", 1)
        try:
            parsed = json.loads(v)
        except json.JSONDecodeError:
            parsed = v
        overrides[k.strip()] = parsed
    return overrides


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, sort_keys=True, indent=2))
        return
    print(json.dumps(payload, sort_keys=True, indent=2))


# ---------------------------------------------------------------------------
# Command handlers (registered in COMMAND_HANDLERS — zero monolithic if/elif)
# ---------------------------------------------------------------------------

def _cmd_recall(args: argparse.Namespace) -> int:
    res = recall_query(
        args.repo_root,
        args.query,
        rebuild=args.rebuild_index,
        in_memory=args.no_write_index,
    )
    _emit(res, as_json=args.json)
    return 0


def _cmd_board(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    lb_dir = root / "research" / "leaderboards"
    idx_path = lb_dir / "index.json"
    if not idx_path.is_file():
        compile_repo(root, check_only=False, rebuild_recall_index=False)
    index_doc = load_json_strict(idx_path)
    surfaces = index_doc.get("surfaces", [])
    if args.track:
        surfaces = [s for s in surfaces if s["track"] == args.track]
    if args.modality:
        surfaces = [s for s in surfaces if s["modality"] == args.modality]
    boards = []
    for s in surfaces:
        p = lb_dir / f"{s['slug']}.json"
        if p.is_file():
            boards.append(load_json_strict(p))
    _emit({"index": index_doc, "boards": boards}, as_json=args.json)
    return 0


def _cmd_capabilities(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    caps = CapabilityRegistry.load(root / "research" / "registry" / "capabilities.json")
    probes = ProbeRegistry.load_dir(root / "research" / "registry" / "probes")
    verified, _, _ = verify_probe_witnesses(probes, repo_root=root, require_witness=False, check_files=False)
    cov = compute_capability_coverage(caps, probes.probes.values(), witness_verified_pairs=verified)
    if args.blind_spots_only:
        payload = {
            "active_suite_blind_spot_count": cov["active_suite_blind_spot_count"],
            "active_suite_blind_spots": cov["active_suite_blind_spots"],
        }
    else:
        payload = cov
    _emit(payload, as_json=args.json)
    return 0


def _cmd_alignment(args: argparse.Namespace) -> int:
    res = check_alignment(
        args.repo_root,
        require_witness=args.require_witness,
        check_files=args.check_files,
        run_goodhart=True,
    )
    _emit(res, as_json=args.json)
    return 0 if res["ok"] else 1


def _cmd_validate(args: argparse.Namespace) -> int:
    res = validate_repo(
        args.repo_root,
        strict=args.strict,
        bloat_check=args.bloat_check,
        check_probe_files=not args.allow_missing_probe_files,
        check_boundary=not args.skip_boundary_ast,
    )
    _emit(res, as_json=args.json)
    return 0 if res["ok"] else 1


def _cmd_probe(args: argparse.Namespace) -> int:
    overrides = _parse_kv_overrides(args.override or [])
    receipt = run_stage_a_probe(
        repo_root=args.repo_root,
        probe_id=args.probe,
        candidate_id=args.candidate,
        control_id=args.control,
        overrides=overrides,
        track=args.track,
        boundary_mode=args.boundary_mode,
        seed=args.seed,
    )
    if args.out:
        atomic_write_json(args.out, receipt)
    _emit(receipt, as_json=args.json)
    return 0 if receipt["outcome"]["verdict"] == "PASS" else 1


def _cmd_study(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    if args.study_action == "new":
        overrides = _parse_kv_overrides(args.override or [])
        out, doc = create_study(
            root,
            study_id=args.id,
            track=args.track,
            evidence_use=args.evidence_use,
            candidate_id=args.candidate,
            control_id=args.control,
            probe_ids=args.probes,
            seeds=args.seeds,
            overrides=overrides,
        )
        _emit({"path": str(out), "study": doc}, as_json=args.json)
        return 0
    path = root / "research" / "evidence" / "studies" / f"{args.id}.json"
    if not path.is_file():
        _emit({"ok": False, "error": f"study not found: {args.id}"}, as_json=args.json)
        return 1
    _emit(load_json_strict(path), as_json=args.json)
    return 0


def _cmd_propose(args: argparse.Namespace) -> int:
    api_diff = json.loads(args.api_diff) if args.api_diff else {}
    out, doc = create_proposal(
        args.repo_root,
        proposal_id=args.id,
        title=args.title,
        theory_id=args.theory,
        capability_id=args.capability,
        track=args.track,
        seat=args.seat,
        toy_evidence_sha256=args.toy_sha,
        api_diff=api_diff,
        summary=args.summary or "",
    )
    _emit({"path": str(out), "proposal": doc}, as_json=args.json)
    return 0


def _cmd_approve(args: argparse.Namespace) -> int:
    docs = approve_proposals(args.repo_root, args.proposal_ids, approved_by=args.by)
    _emit({"approved_count": len(docs), "proposals": docs}, as_json=args.json)
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    root = Path(args.repo_root).resolve()
    data = load_repo_evidence(root)
    defaults = data["defaults"]
    pg = defaults["particlegan"]
    sci = compute_scientific_source_sha256(root)
    overrides = _parse_kv_overrides(args.override or [])
    plan = plan_experiment_dag(
        study_id=args.study,
        candidate_id=args.candidate,
        base_stamp_id=defaults["default_stamp"],
        overrides=overrides,
        core_scientific_sha256=sci["sha256"],
        particlegan_version=pg["version"],
        particlegan_preset=pg["preset"],
        particlegan_sources_sha256=pg["sources_sha256"],
        product_repo=args.product_repo,
        product_commit_sha=args.product_commit,
        product_profile_sha256="sha256:" + "0" * 64,
        model_revision=args.model_rev,
        runtime_cohort={"python": "3.12", "gpu_model": "cpu", "deterministic_scope": True},
        protocol_sha256="sha256:" + "1" * 64,
        evidence_use=args.evidence_use,
        judge_id=args.judge_id,
        include_distill_merge=args.distill_merge,
        artifact_store=ArtifactStore(),
    )
    _emit(plan.to_dict(), as_json=args.json)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from .scheduler import ColabPoolConfig

    sup = StageSupervisor(
        args.lease_dir,
        display_safe_max_seconds=args.max_seconds,
        local_gpus_enabled=args.allow_local_gpus,
        colab_config=ColabPoolConfig(max_workers=args.colab_max_workers),
    )
    cmd_args = list(args.cmd)
    if cmd_args and cmd_args[0] == "--":
        cmd_args = cmd_args[1:]
    if not cmd_args:
        _emit({"ok": False, "error": "run requires command arguments after --"}, as_json=args.json)
        return 2
    res = sup.run_isolated(
        job_id=args.job_id,
        runtime_python=args.runtime_python,
        module_or_script_args=cmd_args,
        cwd=args.repo_root,
        gpu_indices=args.gpu or [],
        max_seconds=args.max_seconds,
        use_nice=not args.no_nice,
        backend=args.backend,
        vram_gib_required=args.vram_gib,
        colab_gpu=args.colab_gpu,
    )
    _emit(res, as_json=args.json)
    return 0 if res["exec_status"] in ("completed", "preempted", "planned_colab_dispatch") else 1


def _cmd_drain(args: argparse.Namespace) -> int:
    lease_dir = Path(args.lease_dir).expanduser().resolve()
    inspected: list[dict[str, Any]] = []
    fenced: list[str] = []
    if lease_dir.is_dir():
        for lock_path in sorted(lease_dir.glob("*.lease")):
            info = verify_lease_liveness(lock_path)
            entry = {"lock_path": str(lock_path), **info}
            inspected.append(entry)
            if info["stale_metadata"]:
                meta = info["metadata"]
                if args.fence_orphans and isinstance(meta.get("pgid"), int) and isinstance(meta.get("pid"), int):
                    if fence_orphan_group(meta["pgid"], meta["pid"], meta.get("start_ticks")):
                        fenced.append(str(lock_path))
                lock_path.with_suffix(lock_path.suffix + ".meta.json").unlink(missing_ok=True)
    _emit({"lease_dir": str(lease_dir), "inspected": inspected, "fenced": fenced}, as_json=args.json)
    return 0


def _cmd_budget(args: argparse.Namespace) -> int:
    ledger = BudgetLedger(args.ledger)
    if args.budget_action == "init":
        doc = ledger.ensure_initialized(
            scope=args.scope,
            usd_limit=args.usd_limit,
            max_judge_calls=args.max_judge_calls,
            gpu_seconds_limit=args.gpu_seconds_limit,
        )
        _emit(doc, as_json=args.json)
        return 0
    if args.budget_action == "status":
        if not Path(args.ledger).is_file():
            _emit(new_budget_ledger_doc(scope="uninitialized", usd_limit=0.0, max_judge_calls=0), as_json=args.json)
            return 0
        _emit(ledger.status(), as_json=args.json)
        return 0
    if args.budget_action == "reserve":
        res = ledger.reserve(
            study_id=args.study,
            tier=args.tier,
            usd_max=args.usd_max,
            calls_max=args.calls_max,
            gpu_seconds_max=args.gpu_seconds_max,
        )
        _emit(res, as_json=args.json)
        return 0
    if args.budget_action == "reconcile":
        res = ledger.reconcile(
            args.reservation_id,
            usd_actual=args.usd_actual,
            calls_actual=args.calls_actual,
            gpu_seconds_actual=args.gpu_seconds_actual,
            status=args.status,
        )
        _emit(res, as_json=args.json)
        return 0
    return 2


def _cmd_resettlement(args: argparse.Namespace) -> int:
    plan = detect_resettlement(args.repo_root)
    if args.write:
        out = Path(args.repo_root).resolve() / "research" / "evidence" / "resettlement-plan.json"
        atomic_write_json(out, plan)
    _emit(plan, as_json=args.json)
    return 0


def _cmd_readout(args: argparse.Namespace) -> int:
    paths = [Path(p) for p in args.receipts]
    doc = synthesize_readout(
        readout_id=args.id,
        receipt_paths=paths,
        modality=args.modality,
        concept=args.concept,
        budget_updates=args.budget_updates,
        metric_version=args.metric_version,
        interaction_verdict=args.interaction_verdict,
    )
    if args.out:
        atomic_write_json(args.out, doc)
    _emit(doc, as_json=args.json)
    return 0


def _cmd_promote(args: argparse.Namespace) -> int:
    res = promote_readout(
        args.repo_root,
        args.readout,
        preflight_only=args.preflight,
        direct_confirmatory=args.direct_confirmatory,
        modality=args.modality,
    )
    _emit(res, as_json=args.json)
    ok = res["preflight"]["eligible"] if args.preflight else res["promoted"]
    return 0 if ok else 1


def _cmd_compile(args: argparse.Namespace) -> int:
    res = compile_repo(
        args.repo_root,
        check_only=args.check,
        rebuild_recall_index=not args.no_recall_index,
    )
    _emit(res, as_json=args.json)
    return 0 if res["ok"] else 1


def _cmd_artifacts(args: argparse.Namespace) -> int:
    store = ArtifactStore(root=args.cas_root, hf_repo=args.hf_repo, hf_rev=args.hf_rev)
    try:
        if args.artifacts_action == "put":
            rec = store.put(args.file)
            _emit(rec.to_dict(), as_json=args.json)
            return 0
        if args.artifacts_action == "inspect":
            info = store.inspect(args.sha256, expected_bytes=args.bytes)
            _emit(info, as_json=args.json)
            return 0 if info["status"] == "PRESENT" else 1
        if args.artifacts_action == "hydrate":
            info = store.hydrate(
                args.sha256,
                expected_bytes=args.bytes,
                dest=args.dest,
                hf_uri=args.hf_uri,
                allow_hf=args.allow_hf,
            )
            _emit(info, as_json=args.json)
            return 0
        if args.artifacts_action == "publish-spec":
            spec = store.publish_spec(args.sha256, hf_repo=args.hf_repo, hf_rev=args.hf_rev)
            _emit(spec, as_json=args.json)
            return 0
    except ArtifactError as exc:
        _emit({"ok": False, "status": exc.status, "error": str(exc)}, as_json=args.json)
        return 1
    return 2


def _cmd_intake(args: argparse.Namespace) -> int:
    pr_body = Path(args.pr_body_file).read_text(encoding="utf-8") if args.pr_body_file else args.pr_body
    res = check_intake(
        args.repo_root,
        incoming_dir=args.dir,
        target_branch=args.target,
        pr_body=pr_body,
    )
    _emit(res, as_json=args.json)
    return 0 if res["ok"] else 1


def _cmd_publish(args: argparse.Namespace) -> int:
    receipt = publish_to_hf(
        args.repo_root,
        dataset_repo=args.dataset_repo,
        space_repo=args.space_repo,
        dry_run=args.dry_run,
        include_cas=args.include_cas,
        cas_root=args.cas_root,
        deploy_space=args.deploy_space,
        space_dir=args.space_dir,
        staging_dir=args.staging_dir,
        receipt_path=args.receipt_out,
        commit_message=args.commit_message,
        verify_live=not args.no_verify,
        require_parquet=args.require_parquet,
    )
    _emit(receipt, as_json=args.json)
    return 0


COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "recall": _cmd_recall,
    "board": _cmd_board,
    "capabilities": _cmd_capabilities,
    "alignment": _cmd_alignment,
    "validate": _cmd_validate,
    "probe": _cmd_probe,
    "study": _cmd_study,
    "propose": _cmd_propose,
    "approve": _cmd_approve,
    "plan": _cmd_plan,
    "run": _cmd_run,
    "drain": _cmd_drain,
    "budget": _cmd_budget,
    "resettlement": _cmd_resettlement,
    "readout": _cmd_readout,
    "promote": _cmd_promote,
    "compile": _cmd_compile,
    "artifacts": _cmd_artifacts,
    "intake": _cmd_intake,
    "publish": _cmd_publish,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="slider-forge", description="particle-sliders-forge CLI")
    parser.add_argument("--repo-root", default=".", help="Repository root path")
    parser.add_argument("--json", action="store_true", default=True, help="Emit structured JSON output")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. recall
    p_rec = sub.add_parser("recall", help="Query unified Forge recall index")
    p_rec.add_argument("--query", required=True)
    p_rec.add_argument("--rebuild-index", action="store_true")
    p_rec.add_argument("--no-write-index", action="store_true")

    # 2. board
    p_bd = sub.add_parser("board", help="Inspect cohort-partitioned leaderboards")
    p_bd.add_argument("--track", default=None)
    p_bd.add_argument("--modality", default=None)

    # 3. capabilities
    p_cap = sub.add_parser("capabilities", help="Inspect capability coverage and active-suite blind spots")
    p_cap.add_argument("--blind-spots-only", action="store_true")

    # 4. alignment
    p_al = sub.add_parser("alignment", help="Check Theories <-> Capabilities <-> Probes alignment & witnesses")
    p_al.add_argument("--require-witness", action="store_true")
    p_al.add_argument("--check-files", action="store_true")

    # 5. validate
    p_val = sub.add_parser("validate", help="Run strict schema, FK, boundary, witness, and bloat validation")
    p_val.add_argument("--strict", action="store_true")
    p_val.add_argument("--bloat-check", action="store_true")
    p_val.add_argument("--allow-missing-probe-files", action="store_true")
    p_val.add_argument("--skip-boundary-ast", action="store_true")

    # 6. probe
    p_pr = sub.add_parser("probe", help="Run low-ceremony Stage A mechanism probe")
    p_pr.add_argument("--probe", required=True)
    p_pr.add_argument("--candidate", required=True)
    p_pr.add_argument("--control", default="particle-joint2-r16-v1")
    p_pr.add_argument("--override", action="append", default=[])
    p_pr.add_argument("--track", default="slider_seat")
    p_pr.add_argument("--boundary-mode", default="strict")
    p_pr.add_argument("--seed", type=int, default=0)
    p_pr.add_argument("--out", default=None)

    # 7. study
    p_st = sub.add_parser("study", help="Create or inspect pre-registered studies")
    st_sub = p_st.add_subparsers(dest="study_action", required=True)
    p_st_new = st_sub.add_parser("new")
    p_st_new.add_argument("--id", required=True)
    p_st_new.add_argument("--track", required=True)
    p_st_new.add_argument("--evidence-use", default="discovery")
    p_st_new.add_argument("--candidate", required=True)
    p_st_new.add_argument("--control", required=True)
    p_st_new.add_argument("--probes", nargs="+", required=True)
    p_st_new.add_argument("--seeds", nargs="+", type=int, required=True)
    p_st_new.add_argument("--override", action="append", default=[])
    p_st_ins = st_sub.add_parser("inspect")
    p_st_ins.add_argument("--id", required=True)

    # 8. propose
    p_prop = sub.add_parser("propose", help="Create a typed CapabilityProposal JSON")
    p_prop.add_argument("--id", required=True)
    p_prop.add_argument("--title", required=True)
    p_prop.add_argument("--theory", required=True)
    p_prop.add_argument("--capability", required=True)
    p_prop.add_argument("--track", required=True)
    p_prop.add_argument("--seat", required=True)
    p_prop.add_argument("--toy-sha", required=True)
    p_prop.add_argument("--api-diff", default="{}")
    p_prop.add_argument("--summary", default="")

    # 9. approve
    p_app = sub.add_parser("approve", help="Approve CapabilityProposal records")
    p_app.add_argument("proposal_ids", nargs="+")
    p_app.add_argument("--by", required=True)

    # 10. plan
    p_plan = sub.add_parser("plan", help="Plan 7-stage Artifact DAG with cache deduplication")
    p_plan.add_argument("--study", required=True)
    p_plan.add_argument("--candidate", required=True)
    p_plan.add_argument("--override", action="append", default=[])
    p_plan.add_argument("--product-repo", default="HyperGAN/particle-sliders")
    p_plan.add_argument("--product-commit", default="0" * 40)
    p_plan.add_argument("--model-rev", default="core-toy")
    p_plan.add_argument("--evidence-use", default="discovery")
    p_plan.add_argument("--judge-id", default="nanogpt:typesafe/jev-1.14")
    p_plan.add_argument("--distill-merge", choices=("distill", "merge"), default=None)

    # 11. run
    p_run = sub.add_parser("run", help="Dispatch an isolated runtime-python job (CPU local or 2-GPU Colab pool)")
    p_run.add_argument("--job-id", required=True)
    p_run.add_argument("--backend", choices=("local-cpu", "colab", "local-gpu"), default="local-cpu")
    p_run.add_argument("--allow-local-gpus", action="store_true", help="Explicit opt-in to touch local workstation GPUs")
    p_run.add_argument("--colab-gpu", default="auto")
    p_run.add_argument("--colab-max-workers", type=int, default=2)
    p_run.add_argument("--vram-gib", type=float, default=0.0)
    p_run.add_argument("--runtime-python", default=sys.executable)
    p_run.add_argument("--lease-dir", default=str(Path.home() / ".cache" / "slider-forge"))
    p_run.add_argument("--gpu", type=int, action="append", default=[])
    p_run.add_argument("--max-seconds", type=int, default=7200)
    p_run.add_argument("--no-nice", action="store_true")
    p_run.add_argument("cmd", nargs=argparse.REMAINDER)

    # 12. drain
    p_dr = sub.add_parser("drain", help="Inspect kernel leases and fence verified orphan groups")
    p_dr.add_argument("--lease-dir", default=str(Path.home() / ".cache" / "slider-forge"))
    p_dr.add_argument("--fence-orphans", action="store_true")

    # 13. budget
    p_bud = sub.add_parser("budget", help="Manage atomic flock-protected BudgetLedger")
    p_bud.add_argument("--ledger", required=True)
    bud_sub = p_bud.add_subparsers(dest="budget_action", required=True)
    p_bi = bud_sub.add_parser("init")
    p_bi.add_argument("--scope", required=True)
    p_bi.add_argument("--usd-limit", type=float, required=True)
    p_bi.add_argument("--max-judge-calls", type=int, required=True)
    p_bi.add_argument("--gpu-seconds-limit", type=float, default=43200.0)
    bud_sub.add_parser("status")
    p_br = bud_sub.add_parser("reserve")
    p_br.add_argument("--study", required=True)
    p_br.add_argument("--tier", required=True)
    p_br.add_argument("--usd-max", type=float, required=True)
    p_br.add_argument("--calls-max", type=int, required=True)
    p_br.add_argument("--gpu-seconds-max", type=float, default=0.0)
    p_bc = bud_sub.add_parser("reconcile")
    p_bc.add_argument("--reservation-id", required=True)
    p_bc.add_argument("--usd-actual", type=float, required=True)
    p_bc.add_argument("--calls-actual", type=int, required=True)
    p_bc.add_argument("--gpu-seconds-actual", type=float, default=0.0)
    p_bc.add_argument("--status", default="reconciled")

    # 14. resettlement
    p_res = sub.add_parser("resettlement", help="Detect stale_upstream readouts vs pinned ParticleGAN release")
    p_res.add_argument("--write", action="store_true")

    # 15. readout
    p_ro = sub.add_parser("readout", help="Synthesize psf-readout-v1 from committed psf-receipt-v1 files")
    p_ro.add_argument("--id", required=True)
    p_ro.add_argument("--receipts", nargs="+", required=True)
    p_ro.add_argument("--modality", default="core")
    p_ro.add_argument("--concept", default="paired-response")
    p_ro.add_argument("--budget-updates", type=int, default=3000)
    p_ro.add_argument("--metric-version", default="v1")
    p_ro.add_argument("--interaction-verdict", default=None)
    p_ro.add_argument("--out", default=None)

    # 16. promote
    p_pm = sub.add_parser("promote", help="Preflight or execute Stage B promotion into defaults.json")
    p_pm.add_argument("--readout", required=True)
    p_pm.add_argument("--preflight", action="store_true")
    p_pm.add_argument("--direct-confirmatory", action="store_true")
    p_pm.add_argument("--modality", default=None)

    # 17. compile
    p_cp = sub.add_parser("compile", help="Compile leaderboards, capability matrix, resettlement, and recall index")
    p_cp.add_argument("--check", action="store_true")
    p_cp.add_argument("--no-recall-index", action="store_true")

    # 18. artifacts
    p_art = sub.add_parser("artifacts", help="Inspect, store, publish, or hydrate external CAS blobs")
    p_art.add_argument("--cas-root", default=None)
    p_art.add_argument("--hf-repo", default=None)
    p_art.add_argument("--hf-rev", default="main")
    art_sub = p_art.add_subparsers(dest="artifacts_action", required=True)
    p_ap = art_sub.add_parser("put")
    p_ap.add_argument("file")
    p_ai = art_sub.add_parser("inspect")
    p_ai.add_argument("sha256")
    p_ai.add_argument("--bytes", type=int, default=None)
    p_ah = art_sub.add_parser("hydrate")
    p_ah.add_argument("sha256")
    p_ah.add_argument("--bytes", type=int, default=None)
    p_ah.add_argument("--dest", default=None)
    p_ah.add_argument("--hf-uri", default=None)
    p_ah.add_argument("--allow-hf", action="store_true")
    p_aps = art_sub.add_parser("publish-spec")
    p_aps.add_argument("sha256")

    # 19. intake
    p_in = sub.add_parser("intake", help="Validate incoming paper-test PRs against develop contract")
    in_sub = p_in.add_subparsers(dest="intake_action", required=True)
    p_inc = in_sub.add_parser("check")
    p_inc.add_argument("--dir", default=None)
    p_inc.add_argument("--target", default="develop")
    p_inc.add_argument("--pr-body", default=None)
    p_inc.add_argument("--pr-body-file", default=None)

    # 20. publish
    p_pub = sub.add_parser("publish", help="Stage and publish Forge evidence to HF Dataset & Static Space")
    p_pub.add_argument("--dry-run", action="store_true", help="Stage and validate locally without network uploads")
    p_pub.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="Target HF Dataset repo id")
    p_pub.add_argument("--space-repo", default=DEFAULT_SPACE_REPO, help="Target HF Static Space repo id")
    p_pub.add_argument("--deploy-space", action="store_true", help="Validate and deploy static leaderboard Space")
    p_pub.add_argument("--space-dir", default=None, help="Static Space source directory (default: ops/hf_space)")
    p_pub.add_argument(
        "--include-cas",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include locally verified CAS blobs referenced by receipts",
    )
    p_pub.add_argument("--cas-root", default=None, help="Override local CAS directory")
    p_pub.add_argument("--staging-dir", default=None, help="Persist staged bundle into this directory")
    p_pub.add_argument("--receipt-out", default=None, help="Override publication receipt output path")
    p_pub.add_argument("--commit-message", default=None, help="Custom Hugging Face commit message")
    p_pub.add_argument("--no-verify", action="store_true", help="Skip live HTTP verification after publish")
    p_pub.add_argument("--require-parquet", action="store_true", help="Fail if pyarrow is unavailable for Parquet")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler = COMMAND_HANDLERS[args.command]
    return handler(args)
