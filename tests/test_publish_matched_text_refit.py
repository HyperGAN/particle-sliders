import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from scripts import publish_matched_text_refit as publisher


def registration():
    board = Path(__file__).parents[1] / "docs/formulation-leaderboard"
    return publisher.read(board / publisher.RECORDS["qwen4"])["registration"]


def test_missing_broken_and_partially_measured_attempt():
    plan = registration()
    row = dict(prompts=8, comparable_prompts=5, broken={"incumbent": 1, "challenger": 1},
               missing={"incumbent": 1, "challenger": 1}, intact={"incumbent": 6, "challenger": 6},
               average_effect_gain={"incumbent": -.1, "challenger": 0.3}, paired_challenger_minus_incumbent=.4)
    source = {"status": "unmeasured", "primary_strength": 1,
              "bound": dict(plan=plan["independent_panel"]["sha256"], incumbent=plan["source_raw_sha256"],
                            challenger="ab"*32),
              "by_strength": [dict(row, strength=s) for s in plan["independent_panel"]["strengths_scored"]]}
    job_id = "00000000-0000-4000-8000-000000000001"
    ids = dict(job_id=job_id, attempt=1)
    outcome = dict(**ids, status="failed")
    record = {"registration": plan, "attempts": [outcome]}
    assert publisher.add_outcome(record, outcome) == record
    partial = dict(outcome, independent_panel=publisher.public_panel(source, plan, "ab"*32, **ids))
    enriched = publisher.add_outcome(record, partial)
    assert publisher.add_outcome(enriched, partial) == enriched
    assert publisher.add_outcome(enriched, outcome) == enriched
    for other in ("measured", "diverged"):
        with pytest.raises(ValueError):
            publisher.add_outcome(record, dict(outcome, status=other))
    # The two product reporters share SHA bindings. Inkling also supplies the Studio run identity.
    source["bound"].update(source_job=plan["source_job"], challenger_job=job_id,
                           challenger_attempt=1, local_path="private")
    checked = publisher.public_panel(source, plan, "ab"*32, **ids)
    assert checked == partial["independent_panel"]
    source["bound"]["challenger_attempt"] = 2
    with pytest.raises(ValueError, match="challenger_attempt"):
        publisher.public_panel(source, plan, "ab"*32, **ids)
    source["bound"]["challenger_attempt"] = 1
    source["status"] = "measured"
    with pytest.raises(ValueError, match="missing"):
        publisher.public_panel(source, plan, "ab"*32, **ids)
    source["status"] = "unmeasured"
    source["by_strength"][0]["comparable_prompts"] = 1
    with pytest.raises(ValueError, match="matched denominator"):
        publisher.public_panel(source, plan, "ab"*32, **ids)


def test_partial_failure_and_verified_fit(tmp_path):
    plan = deepcopy(registration())
    for filename, key in (("frozen-targets.pt", "targets_sha256"), ("teachers.json", "teachers_sha256")):
        p = tmp_path / filename
        p.write_bytes(filename.encode())
        plan[key] = publisher.digest(p)
    raw = tmp_path / "trained.safetensors"
    raw.write_bytes(b"fixture")
    job = tmp_path / "job.json"
    data = {"id": "00000000-0000-4000-8000-000000000001", "attempt": 2, "status": "failed",
            "source": plan["source_job"], "sha256": plan["request_sha256"], "step": 448,
            "error": "selection failed at /private/path"}
    job.write_text(json.dumps(data))
    args = argparse.Namespace(job=job, fit_dir=None, panel=None, app_comparison=None, product_report=None)
    status = publisher.terminal_record(plan, args)
    assert "raw_sha256" not in status and "/private" not in repr(status) and status["status"] == "failed"
    fit = {"weights": "raw", "ema_decay": None, "formulation": "anima-2b-v2", "particlegan": "0.16.2",
           "updates": 448, "seed": plan["seed"], "rates": plan["rates"], "schedule_horizon": plan["horizon"]}
    (tmp_path / "fit-complete.json").write_text(json.dumps({"raw_sha256": publisher.digest(raw), "fit": fit}))
    args.fit_dir = tmp_path
    assert publisher.terminal_record(plan, args)["raw_sha256"] == hashlib.sha256(b"fixture").hexdigest()
    data["status"] = "completed"
    job.write_text(json.dumps(data))
    assert publisher.terminal_record(plan, args)["raw_sha256"] == publisher.digest(raw)
    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        publisher.terminal_record(plan, args)


def test_terminal_unverified_studio_completion_is_publishable(tmp_path):
    plan = registration()
    job = tmp_path / "job.json"
    data = dict(id="00000000-0000-4000-8000-000000000001", attempt=2, status="completed",
                source=plan["source_job"], sha256=plan["request_sha256"], matched_integrity="failed")
    job.write_text(json.dumps(data))
    args = argparse.Namespace(job=job, fit_dir=None, panel=None, app_comparison=None, product_report=None)
    record = publisher.terminal_record(plan, args)
    assert record["terminal_fit_issue"] == "failed" and "raw_sha256" not in record
    args.fit_dir = tmp_path / "00000000-0000-4000-8000-000000000002" / "1" / "fit"
    with pytest.raises(ValueError, match="lineage"):
        publisher.terminal_record(plan, args)


def test_interrupted_native_trace_and_same_error_enrichment(tmp_path, monkeypatch):
    plan = registration()
    run_id = "00000000-0000-4000-8000-000000000001"
    monkeypatch.setattr(publisher, "RUNS", tmp_path)
    metrics = tmp_path / run_id / "1/fit/metrics.jsonl"
    metrics.parent.mkdir(parents=True)
    metrics.write_bytes(b'{"step":0}\n{"step":1,"g_loss":3.1,"d_loss":0.8}\n{"step":2,')
    data = dict(id=run_id, attempt=1, status="failed", step=0, error=publisher.WORKER_SIGTERM,
                source=plan["source_job"], sha256=plan["request_sha256"],
                native_stability=dict(fit_attempt=1, updates=1, finite_losses=True,
                                      trace_sha256=publisher.digest(metrics)))
    args = argparse.Namespace(job=tmp_path / "job.json", metrics=None, fit_dir=None, panel=None,
                              app_comparison=None, product_report=None)
    args.job.write_text(json.dumps(data))
    outcome = publisher.terminal_record(plan, args)
    assert outcome["native_stability"] == data["native_stability"]
    assert outcome["status"] == "failed" and outcome["reported_step"] == 0
    assert outcome["failure_class"] == "service_interrupted" and "raw_sha256" not in outcome
    old = {k: v for k, v in outcome.items() if k != "native_stability"}
    old["failure_class"] = "job_error"
    report = publisher.add_outcome({"attempts": [old]}, outcome)
    assert report["attempts"][0]["initial_failure_class"] == "job_error"
    assert publisher.add_outcome(report, outcome) == report
    with pytest.raises(ValueError):
        publisher.add_outcome({"attempts": [dict(old, error_sha256="ac"*32)]}, outcome)
    args.metrics = tmp_path / run_id / "2/fit/metrics.jsonl"
    with pytest.raises(ValueError, match="different job or attempt"):
        publisher.terminal_record(plan, args)
    args.metrics = metrics
    metrics.write_bytes(metrics.read_bytes() + b'{}')
    with pytest.raises(ValueError, match="trace_sha256"):
        publisher.terminal_record(plan, args)
    del data["native_stability"]
    data["error"] += " (unrelated)"
    args.job.write_text(json.dumps(data))
    metrics.write_bytes(b'{"step":1,"g_loss":NaN,"d_loss":0.8}\n')
    result = publisher.terminal_record(plan, args)
    assert result["native_stability"]["finite_losses"] is False
    assert result["failure_class"] == "job_error"
    metrics.write_bytes(b'{"step":0}\n')
    assert publisher.terminal_record(plan, args)["native_stability"]["finite_losses"] is None
    metrics.write_bytes(b'{"step":2,"g_loss":0.0,"d_loss":1}\n')
    with pytest.raises(ValueError, match="Missing or repeated"):
        publisher.terminal_record(plan, args)
