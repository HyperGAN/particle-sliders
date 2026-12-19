"""Run the five preregistered, offline audits for one product; see the R2 README."""

import argparse
import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import j1_order
import j2_topology
import j3_window
import j4_pool
import j5_factors
from cohorts import boss, collection, trial
from inputs import Evidence, digest


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "product",
        choices=("anima", "qwen35", "glimmer", "glide", "nova", "illustrious"),
    )
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--clone", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    product = args.product
    workspace = args.workspace.resolve()
    commit = git(args.clone, "rev-parse", "HEAD")
    e = Evidence(workspace)
    compare = j2_topology.Comparisons()
    admissions, attempts, outputs, details = [], [], {}, {}
    files = git(args.clone, "ls-files", "*.json").splitlines()
    tracked = []
    for name in files:
        raw = (args.clone / name).read_bytes()
        if b'"body_sha256"' in raw or b'"response_sha256"' in raw:
            data = json.loads(raw)
            if isinstance(data, dict) and ("binding" in data or "request" in data):
                tracked.append(name)
    if tracked:
        raise ValueError("new tracked receipts need explicit run binding")
    legacy = workspace / "vibe-validation-20261117"
    if product == "anima":
        details["boss"] = boss(
            e, workspace / "anima-final-boss-post-training-20261126", compare, outputs
        )
    if product in ("illustrious", "nova"):
        details["image_trial"] = trial(
            e,
            workspace / "native-vibe-trials-20261127" / product,
            compare,
            outputs,
            admissions,
            attempts,
        )
    histories = {
        "anima": ["native-live-collection-v1"],
        "qwen35": ["qwen35-native-vibe-v2", "qwen35-native-vibe-v3"],
        "glimmer": [
            "glimmer-native-vibe-v1/glimmer",
            "glimmer-native-vibe-v1/meta-glimmer",
        ],
    }
    details["collections"] = []
    for name in histories.get(product, []):
        source = (
            workspace / "judge-audit-receipts-20261121" / ("vibe-" + name + ".json")
        )
        expected = e.read(source)["collection_sha256"] if source.is_file() else None
        details["collections"].append(
            collection(
                e,
                legacy / name / "collection/collection.json",
                compare,
                outputs,
                expected,
            )
        )
    order = j1_order.audit(e.readings.values(), e.media)
    for image, row in outputs.items():
        if "features" not in row:
            row["features"] = e.image_features(image)
    names = (
        ["reply_characters"]
        if product in ("qwen35", "glimmer")
        else ["png_bytes", "mean_saturation", "mean_brightness"]
    )
    catalog = {
        "tracked_json_files": len(files),
        "tracked_request_receipts": tracked,
        "tracked_progress": [f for f in files if f.endswith("teacher-progress.json")],
        "run_receipt_status": dict(e.status),
        "verified_media": len(e.media),
        "unique_successful_request_answers": len(e.readings),
        "details": details,
        "questions": [
            {"model": m, "role": r, "digest": q, "n": n}
            for (m, r, q), n in sorted(e.questions.items())
        ],
    }
    method = {
        "workstream": "R2",
        "kind": "retained",
        "product_repo": git(args.clone, "remote", "get-url", "origin"),
        "product_commit": commit,
        "repo_sha": commit,
        "pr": None,
        "junit": None,
        "exit_code": 0,
        "command": shlex.join(
            [
                "python",
                "research/toys/R2/retained/audit.py",
                product,
                "--workspace",
                str(workspace),
                "--clone",
                str(args.clone),
                "--output",
                str(args.output),
            ]
        ),
        "files_read": len(e.manifest),
        "relative_paths_and_file_bytes_manifest_sha256": digest(e.manifest),
        "input_scope": details,
        "verified_media_set_sha256": digest(sorted(e.media)),
        "notes": "Product commit identifies inspected checkout. Historical runs bind by their own hashed inputs. No network or model calls.",
    }
    reports = {
        "inventory": catalog,
        "J1": {"groups": order},
        "J2": compare.report(),
        "J3": j3_window.audit(admissions, order),
        "J4": j4_pool.audit(attempts),
        "J5": j5_factors.audit(outputs, names),
    }
    args.output.mkdir(exist_ok=True, parents=True)
    for name, result in reports.items():
        text = json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
        row = dict(
            method,
            check=name,
            metrics=result,
            log_sha256=hashlib.sha256((text + "\n").encode()).hexdigest(),
        )
        path = args.output / f"retained-{product}-{name}.json"
        path.write_text(
            json.dumps(row, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
        print(text)


if __name__ == "__main__":
    main()
