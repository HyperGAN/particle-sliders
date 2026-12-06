#!/usr/bin/env python3
"""Record a terminal Studio refit or attach its independently measured matched panel."""
import argparse
import base64
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from uuid import UUID


REPOSITORY = "HyperGAN/particle-sliders"
RECORDS = {
    "qwen4": "studio-qwen4-kvothe-paired-refit.json",
    "inkling": "studio-inkling-paired-refit.json",
}
RUNS = Path("/ml2/sliders/sliders.ntcai.xyz/data-demo/text-runs")
STATUS = {"completed", "failed", "cancelled", "diverged"}
ARMS = ("incumbent", "challenger")
WORKER_SIGTERM = "Local worker exited signal: 15 (SIGTERM) without a result"
WORKER_SIGTERM_SHA256 = hashlib.sha256(WORKER_SIGTERM.encode()).hexdigest()
INTEGRITY_REJECTION = "The selected text slider failed held-out response integrity"
FAILURE_HASHES = {
    "service_interrupted": WORKER_SIGTERM_SHA256,
    "held_out_integrity_rejection": hashlib.sha256(INTEGRITY_REJECTION.encode()).hexdigest(),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def count(value):
    return type(value) is int and value >= 0


def public_panel(source, plan, raw, *, job_id, attempt):
    """The panel runner owns sample generation and judging. Publish bounded fields only."""
    expected = plan["independent_panel"]
    hashes = {"plan": expected["sha256"], "incumbent": plan["source_raw_sha256"], "challenger": raw}
    bound = source["bound"]
    require(all(bound.get(key) == value for key, value in hashes.items()),
            "Independent panel belongs to different arms or protocol")
    ids = {"source_job": plan["source_job"], "challenger_job": job_id, "challenger_attempt": attempt}
    for key, value in ids.items():
        if key in bound:
            require(bound[key] == value, f"Independent panel has a different {key}")
    require(source["status"] in ("measured", "unmeasured") and
            source["primary_strength"] == expected["primary_strength"], "Unexpected panel or primary strength")
    rows = []
    for row in source["by_strength"]:
        n = expected["prompts"]
        require(row["prompts"] == n and count(row["comparable_prompts"]), "Malformed panel count")
        result = {"strength": row["strength"], "prompts": n, "comparable_prompts": row["comparable_prompts"]}
        for key in ("missing", "broken"):
            counts = row[key]
            require(isinstance(counts, dict) and set(counts).issubset(ARMS), "Invalid arm in panel count")
            # The registered Qwen scorer serializes Counter objects and omits zero-valued arms.
            result[key] = {arm: counts.get(arm, 0) for arm in ARMS}
        for key in ("intact", "average_effect_gain"):
            require(isinstance(row[key], dict) and set(row[key]) == set(ARMS), "Missing or unknown panel arm")
            result[key] = {arm: row[key][arm] for arm in ARMS}
        for arm in ARMS:
            counts = [result[key][arm] for key in ("missing", "broken", "intact")]
            gain = result["average_effect_gain"][arm]
            require(all(count(x) for x in counts) and sum(counts) == n and
                    (number(gain) if counts[2] else gain is None), "Incomplete arm denominator")
        comparable = result["comparable_prompts"]
        intact = list(result["intact"].values())
        require(max(0, sum(intact) - n) <= comparable <= min(intact), "Invalid matched denominator")
        diff = row["paired_challenger_minus_incumbent"]
        require(number(diff) if comparable else diff is None, "Missing or unqualified paired difference")
        if source["status"] == "measured":
            require(not any(result["missing"].values()), "Measured panel contains missing readings")
        result["paired_challenger_minus_incumbent"] = diff
        rows.append(result)
    require([r["strength"] for r in rows] == expected["strengths_scored"], "Unregistered strength grid")
    return {"status": source["status"], "bound": hashes, "primary_strength": source["primary_strength"],
            "by_strength": rows}


def checked_fit(root, plan):
    fit_done = root / "fit-complete.json"
    if fit_done.is_file():
        saved = read(fit_done)
        fit = saved["fit"]
        raw_sha = saved["raw_sha256"]
    else:
        fit = read(root / "result.json")
        raw_sha = fit["raw_sha256"]
    require(fit["weights"].lower() == "raw" and fit.get("ema_decay") is None and
            fit["formulation"] == "anima-2b-v2" and fit["particlegan"] == "0.16.2" and
            fit["updates"] == plan["updates"] and fit["seed"] == plan["seed"] and
            fit["schedule_horizon"] == plan["horizon"] and fit["rates"] == plan["rates"],
            "Native fit differs from registered formulation or budget")
    for filename, sha in (("trained.safetensors", raw_sha), ("teachers.json", plan["teachers_sha256"]),
                          ("frozen-targets.pt", plan["targets_sha256"])):
        require(digest(root / filename) == sha, "Native fit digest mismatch for " + filename)
    return raw_sha


def confirmation_counts(root, raw):
    """Bind the selected held-out readings to this RAW and its native fit receipt."""
    result = read(root / "confirmation.json")
    selected = read(root / "confirmation-selection.json")
    fit = read(root / "fit-complete.json")
    encoded = json.dumps(fit, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    require(fit["raw_sha256"] == selected["raw_sha256"] == raw and
            selected["fit_sha256"] == result["fit_sha256"] == hashlib.sha256(encoded).hexdigest() and
            number(result["alpha"]) and result["alpha"] == selected["alpha"] and
            result["schedule"] == selected["schedule"], "Confirmation belongs to a different fit or selection")
    rows = result["pairs"]
    prompts = {row["prompt"] for row in rows}
    require(len(prompts) == len(rows) == len(selected["prompts"]) > 0 and
            prompts <= set(selected["prompts"] + selected["reserve"]), "Invalid native confirmation membership")
    counts = {"strength": result["alpha"], "prompts": len(rows), "intact": 0, "broken": 0, "missing": 0}
    for row in rows:
        score = row["on_score"]
        if score is None:
            counts["missing"] += 1
            require(row["intact"] is False, "Missing held-out reading labeled intact")
        else:
            broken = score["broken"]
            require(number(broken) and 0 <= broken <= 1 and row["intact"] is (broken < 0.5),
                    "Inconsistent measured integrity reading")
            counts["broken" if broken >= 0.5 else "intact"] += 1
    status = "failed" if counts["broken"] else "unmeasured" if counts["missing"] else "measured"
    require(result["status"] == status and result["intact"] is (status == "measured"),
            "Held-out confirmation status disagrees with its readings")
    counts.update(status=status, confirmation_sha256=digest(root / "confirmation.json"))
    return counts, prompts


def app_panels(source):
    """Studio ranking and confirmation stay separate from the independently frozen panel."""
    result = {}
    for key in ("fixed_strength_one", "selected_ranking", "selected_confirmation", "confirmation"):
        if key not in source:
            continue
        row = source[key]
        sums = ("incumbent_arm_mean", "challenger_arm_mean", "matched_effect_gain_difference")
        require(all(row[k] is None or number(row[k]) for k in sums) and
                count(row["matched_count"]) and count(row["matched_gains_count"]) and
                row["matched_gains_count"] <= row["matched_count"], "Invalid Studio comparison summary")
        result[key] = {k: row[k] for k in (*sums, "matched_count", "matched_gains_count")}
        for arm in ARMS:
            total, intact, strength = (f"{arm}_{field}" for field in ("prompt_count", "intact_count", "strength"))
            if total in row or intact in row:
                require(count(row.get(total)) and count(row.get(intact)) and
                        row["matched_count"] <= row[total] and row["matched_gains_count"] <= row[intact] <= row[total],
                        "Invalid Studio intact/prompt counts")
                result[key].update({total: row[total], intact: row[intact]})
            if strength in row:
                require(number(row[strength]), "Invalid Studio comparison strength")
                result[key][strength] = row[strength]
    require(result, "Studio comparison has no publishable matched panel")
    return result


def native_trace(job, job_id, budget, metrics_path):
    """Read committed optimizer rows from the current attempt and bind the exact trace bytes."""
    attempt = job["attempt"]
    claimed = job.get("native_stability", {})
    expected = RUNS / job_id / str(attempt) / "fit" / "metrics.jsonl"
    if metrics_path is None and claimed.get("fit_attempt") != attempt:
        if job.get("error") != WORKER_SIGTERM or not expected.is_file():
            return None
    if metrics_path is not None:
        require(metrics_path.resolve() == expected.resolve(), "Native trace belongs to a different job or attempt")
    data = expected.read_bytes()
    updates = 0
    finite = True
    for line in data.splitlines(keepends=True):
        # A terminated worker can leave an incomplete record at the end of the file.
        if not line.endswith(b"\n"):
            break
        row = json.loads(line)
        step = row["step"]
        require(count(step), "Invalid native step")
        if step == 0:
            continue
        require(step == updates + 1 and step <= budget, "Missing or repeated native optimizer step")
        losses = (row["g_loss"], row["d_loss"])
        require(all(type(value) in (int, float) for value in losses), "Invalid native optimizer loss")
        updates = step
        finite = finite and all(math.isfinite(value) for value in losses)
    verified = {"fit_attempt": attempt, "updates": updates, "finite_losses": finite if updates else None,
                "trace_sha256": hashlib.sha256(data).hexdigest()}
    for key, value in verified.items():
        if key in claimed and value is not None:
            require(type(claimed[key]) is type(value) and claimed[key] == value, "Native trace disagrees with " + key)
    return verified


def terminal_record(registration, args):
    job = read(args.job)
    job_id = str(UUID(job.get("id") or job["job_id"]))
    require(job.get("source") == registration["source_job"] and
            job.get("sha256") == registration["request_sha256"], "Unexpected source job or admission fingerprint")
    attempt = job["attempt"]
    require(type(attempt) is int and attempt > 0 and job["status"] in STATUS, "A terminal Studio attempt is required")
    require(job.get("model_id") in (None, registration["model"]), "Wrong Studio model")
    outcome = {"job_id": job_id, "attempt": attempt, "status": job["status"]}
    if count(job.get("step")):
        outcome["reported_step"] = job["step"]
    trace = native_trace(job, job_id, registration["updates"], getattr(args, "metrics", None))
    if trace is not None:
        outcome["native_stability"] = trace
    issue = job.get("matched_integrity")
    if issue in ("failed", "no committed fit"):
        outcome["terminal_fit_issue"] = issue
    if job["status"] != "completed":
        error = str(job.get("error") or "")
        if error:
            outcome["error_sha256"] = hashlib.sha256(error.encode()).hexdigest()
            outcome["failure_class"] = ("service_interrupted" if error == WORKER_SIGTERM else
                                        "out_of_memory" if "out of memory" in error.lower() else
                                        "nonfinite" if re.search("non.?finite|diverg|\\bnan\\b", error, re.I) else
                                        "job_error")
    # A resumed Studio attempt may select and publish a fit saved by an earlier attempt.
    fit_dir = args.fit_dir or RUNS / job_id / str(attempt) / "fit"
    check_rejection = (job["status"] == "failed" and job.get("error") == INTEGRITY_REJECTION and
                       "terminal_fit_issue" not in outcome and (fit_dir / "confirmation.json").is_file() and
                       (fit_dir / "confirmation-selection.json").is_file() and (fit_dir / "fit-complete.json").is_file())
    if (job["status"] != "completed" or "terminal_fit_issue" in outcome) and not (
            args.panel or args.app_comparison or args.fit_dir or check_rejection):
        return outcome
    fit_attempt = attempt
    if fit_dir.name == "fit" and fit_dir.parent.name.isdecimal():
        fit_attempt = int(fit_dir.parent.name)
        require(fit_dir.parent.parent.name == job_id and 0 < fit_attempt <= attempt, "Wrong native fit lineage")
    raw = checked_fit(fit_dir, registration)
    outcome.update(raw_sha256=raw, fit_attempt=fit_attempt)
    if check_rejection:
        challenger, prompts = confirmation_counts(fit_dir, raw)
        if challenger["broken"]:
            outcome["failure_class"] = "held_out_integrity_rejection"
            evidence = {"challenger": challenger}
            incumbent_dir = RUNS / registration["source_job"] / str(registration["source_attempt"]) / "fit"
            if (incumbent_dir / "confirmation.json").is_file():
                incumbent, original_prompts = confirmation_counts(incumbent_dir, registration["source_raw_sha256"])
                evidence.update(incumbent=incumbent, matched_prompts=len(original_prompts & prompts))
            outcome["selected_confirmation_integrity"] = evidence
    if args.panel:
        outcome["independent_panel"] = public_panel(read(args.panel), registration, raw, job_id=job_id, attempt=fit_attempt)
    if args.app_comparison:
        data = read(args.app_comparison)
        require(data.get("frozen_targets_sha256", data.get("source_sha256")) == registration["targets_sha256"], "Studio input mismatch")
        outcome["studio_panels"] = app_panels(data)
    if args.product_report:
        prefix = f"https://github.com/HyperGAN/{registration['product_repository']}/blob/"
        require(args.product_report.startswith(prefix) and
                re.fullmatch(r"(?:main|[a-f0-9]{40})/[\w./-]+", args.product_report[len(prefix):]),
                "Unexpected product result URL")
        outcome["product_report"] = args.product_report
    return outcome


def add_outcome(report, entry):
    out = deepcopy(report)
    old = next((v for v in out["attempts"] if (v["job_id"], v["attempt"]) ==
                (entry["job_id"], entry["attempt"])), None)
    if old is None:
        out["attempts"].append(entry)
    else:
        for key, value in entry.items():
            if key in old and old[key] != value:
                if key == "failure_class" and "job_error" in (old[key], value):
                    refined = value if old[key] == "job_error" else old[key]
                    require(refined in FAILURE_HASHES and
                            old.get("error_sha256") == entry.get("error_sha256") == FAILURE_HASHES[refined],
                            "Terminal error identity changed")
                    if value == "job_error":
                        continue
                    if refined == "held_out_integrity_rejection":
                        require(entry.get("selected_confirmation_integrity", {}).get("challenger", {}).get("broken", 0) > 0,
                                "No measured broken held-out reading")
                    old["initial_failure_class"] = old[key]
                elif key == "selected_confirmation_integrity":
                    require(all(old[key][field] == v for field, v in value.items() if field in old[key]),
                            "Existing held-out integrity readings changed")
                    old[key].update(value)
                    continue
                elif key == "studio_panels":
                    for panel, fields in value.items():
                        saved = old[key].setdefault(panel, {})
                        require(all(saved[field] == v for field, v in fields.items() if field in saved),
                                "Existing Studio panel measurements changed")
                        saved.update(fields)
                    continue
                else:
                    require(key == "independent_panel" and old[key]["status"] == "unmeasured",
                            f"Existing terminal evidence changed in {key}")
            old[key] = value
    return out


def gh_api(path, payload=None):
    args = ["gh", "api", path]
    if payload is not None:
        args.extend(["--method", "PUT", "--input", "-"])
    return subprocess.run(args, input=json.dumps(payload) if payload is not None else None,
                          check=True, text=True, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=RECORDS)
    parser.add_argument("--job", required=True, type=Path)
    parser.add_argument("--fit-dir", type=Path)
    parser.add_argument("--metrics", type=Path, help="Current native attempt’s metrics.jsonl for verified step and loss counts")
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--app-comparison", type=Path)
    parser.add_argument("--product-report")
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and print the updated record without publishing")
    args = parser.parse_args()
    filename = RECORDS[args.model]
    endpoint = f"repos/{REPOSITORY}/contents/docs/formulation-leaderboard/{filename}"
    for _ in range(4):
        source = json.loads(gh_api(endpoint + "?ref=main").stdout)
        current = json.loads(base64.b64decode(source["content"]))
        updated = add_outcome(current, terminal_record(current["registration"], args))
        data = (json.dumps(updated, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
        if args.dry_run:
            print(data.decode(), end="")
            return
        if updated == current:
            print("Matching result already published:", source["html_url"])
            return
        body = {"branch": "main", "sha": source["sha"], "message": "Publish matched Studio result for " + args.model,
                "content": base64.b64encode(data).decode()}
        try:
            reply = json.loads(gh_api(endpoint, body).stdout)
        except subprocess.CalledProcessError as exc:
            if "409" in exc.stderr or "does not match" in exc.stderr:
                continue
            raise RuntimeError(exc.stderr.strip()) from None
        print(reply["content"]["html_url"])
        return
    raise RuntimeError("Concurrent publications changed the branch; retry with the same inputs")


if __name__ == "__main__":
    main()
