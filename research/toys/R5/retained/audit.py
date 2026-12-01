"""Audit retained teacher collections without issuing model or judge requests."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
import time

import numpy as np
from scipy.stats import spearmanr

from readers import Source, best_of, digest, file_hash, final_boss, teacher_file


def summary(source, vibe, rows, details):
    chosen = [r for r in rows if r.admitted and r.selected is not None]
    features = sorted({f for r in rows for vals, _ in r.options for f in vals})
    text = all(f not in features for f in ("hue_turns", "brightness"))
    exempt = sorted(set(re.findall(r"\b\w+\b", vibe.casefold()))) if text else []
    c1, c2, c3 = {}, {}, {}
    candidates = sum(len(r.options) for r in rows)
    # These selections use scene identifiers to keep repeated attempts in a single
    # bootstrap unit. Compare a within-scene choice separately from whole-scene admission.
    scene_rows = defaultdict(list)
    for row in rows:
        scene_rows[row.scene].append(row)

    def bootstrap(groups):
        x = np.array(groups, dtype=float)
        rng = np.random.default_rng(411)
        indices = rng.integers(len(x), size=(1000, len(x)))
        return x.mean(), x[indices].mean(axis=1)

    for feature in features:
        directions = set()
        def value(option):
            data, fallback = option
            return data.get(feature, fallback)
        values = np.array([value(r.options[r.selected]) for r in chosen])
        if len(values) >= 12:
            mean = float(values.mean())
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            share = float(np.mean(np.sign(mean) * values > 0))
            flag = feature not in exempt and share >= 0.8 and abs(mean) > 2 * se
            c1[feature] = dict(mean=mean, standard_error=se, sign_share=share, flag=bool(flag))
            if flag:
                directions.add(1 if mean > 0 else -1)
        if candidates >= 50:
            within, accepted, rejected = [], [], []
            within_count = 0
            for attempts in scene_rows.values():
                contrasts = []
                scored = []
                for r in attempts:
                    v = [value(o) for o in r.options]
                    scored.extend(v)
                    if r.selected is not None and len(v) >= 2:
                        other = [x for i, x in enumerate(v) if i != r.selected]
                        contrasts.append(v[r.selected] - np.mean(other))
                        within_count += len(v)
                if contrasts:
                    within.append(float(np.mean(contrasts)))
                if scored:
                    group = accepted if any(r.admitted for r in attempts) else rejected
                    group.append(float(np.mean(scored)))
            arms = {}
            if within_count >= 50 and len(within) >= 2:
                arms["chosen_minus_other"] = (*bootstrap(within), [len(within)])
            if min(len(accepted), len(rejected)) >= 2:
                # Independent group draws preserve the observed sample sizes.
                a = np.array(accepted)
                b = np.array(rejected)
                rng = np.random.default_rng(411)
                samples = (rng.choice(a, (1000, len(a))).mean(axis=1)
                           - rng.choice(b, (1000, len(b))).mean(axis=1))
                arms["admitted_minus_rejected"] = (a.mean()-b.mean(), samples, [len(a), len(b)])
            c2[feature] = {}
            for arm, (estimate, samples, counts) in arms.items():
                lo, hi = np.quantile(samples, (0.025, 0.975))
                flag = feature not in exempt and (lo > 0 or hi < 0)
                c2[feature][arm] = dict(mean=estimate, interval95=[lo, hi],
                                        scenes=counts, contributing_scored_options=(within_count if arm == "chosen_minus_other" else candidates),
                                        flag=bool(flag))
                if flag:
                    directions.add(1 if estimate > 0 else -1)
        for direction in sorted(directions):
            rounds = defaultdict(list)
            # Follow the observed direction (e.g. darkening), including both
            # directions when C1 and the selection contrasts disagree.
            for row in chosen:
                if row.round is not None:
                    delta = value(row.options[row.selected])
                    rounds[row.round].append(direction * delta > 0)
            shares = {k: float(np.mean(v)) for k, v in sorted(rounds.items())}
            rho = None
            if len(shares) >= 3 and len(set(shares.values())) > 1:
                rho = float(spearmanr(list(shares), list(shares.values())).statistic)
            direction_name = "decrease" if direction == -1 else "increase"
            c3[f"{feature}_{direction_name}"] = dict(
                round_shares=shares, counts={k: len(v) for k, v in rounds.items()},
                rho=rho, flag=(rho >= 0.5 if rho is not None else None))

    # C4 compares *unique scenes*. A scene that failed twice before admission
    # contributes once to each applicable group.
    frames, kept = Counter(), Counter()
    for attempts in scene_rows.values():
        observed = {r.frame for r in attempts}
        if len(observed) != 1:
            raise ValueError("Scene framing changed within the collection")
        frame = next(iter(observed))
        if frame is not None:
            frames[frame] += 1
            kept[frame] += any(r.admitted for r in attempts)
    c4 = {}
    if kept.total() and frames.total() == len(scene_rows):
        for f in sorted(frames):
            a, b = kept[f] / kept.total(), frames[f] / frames.total()
            c4[f] = dict(admitted_share=a, candidate_share=b,
                         flag=(0.1 <= a <= 0.9 and abs(a - b) > 0.2))
    return dict(vibe=vibe, attempts=len(rows), unique_scenes=len(scene_rows),
                scored_options=candidates, admitted=len(chosen), feature_count=len(features),
                exempt_features=exempt, details=details,
                c1=dict(status="measured" if c1 else "fewer than 12 admissions", features=c1),
                c2=dict(status="measured" if any(c2.values()) else "insufficient scored options or contrast groups",
                        features=c2), c3=dict(status="measured" if any(v["rho"] is not None for v in c3.values())
                        else "insufficient flagged features or distinct measured rounds", features=c3),
                c4=dict(status="measured" if c4 else "missing recorded frames or empty pool", frames=c4))


def collections_for(product, workspace):
    old = workspace / "vibe-validation-20261117"
    audit = workspace / "judge-audit-receipts-20261121"
    if product in ("qwen35", "glimmer", "anima"):
        glob_pattern = {"qwen35":"qwen35-native-vibe-v*/**/collection.json",
                        "glimmer":"glimmer-native-vibe-v1/**/collection.json",
                        "anima":"native-live-collection-v1/**/collection.json"}[product]
        for path in sorted(old.glob(glob_pattern)):
            slug = str(path.relative_to(old).parent.parent).replace("/", "-")
            previous = audit / f"vibe-{slug}.json"
            yield slug, best_of, (path, previous if previous.exists() else None)
    if product == "anima":
        root = workspace / "anima-final-boss-post-training-20261126"
        for arm in ("working", "portraits-original", "portraits2-original", "portraits24-original"):
            yield arm, final_boss, (root, arm)
        for path in sorted((workspace / "anima-vibe-regime-20261126").glob("*/teachers.json")):
            yield path.parent.name, teacher_file, (path,)
        root = workspace / "anima-non-turbo-mage-rates-20261130"
        for path in sorted(root.glob("*/teachers.json")):
            yield "mage-" + path.parent.name, teacher_file, (path,)
    if product in ("nova", "illustrious-xl"):
        name = product.split("-")[0]
        yield "pirate-captain", teacher_file, (workspace / "native-vibe-trials-20261127" / name / "teachers.json",)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=("anima","qwen35","glimmer","illustrious-xl","nova"))
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--clone", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    product = args.product
    def git(*cmd):
        return subprocess.check_output(["git","-C",str(args.clone),*cmd],text=True).strip()
    tracked = git("ls-files", "*.json").splitlines()
    progress = [p for p in tracked if Path(p).name in ("teachers.json","teacher-progress.json","collection.json")]
    judgments = []
    for name in tracked:
        if re.search(rb'"(?:body_sha256|response_sha256)"\s*:', (args.clone/name).read_bytes()):
            judgments.append(name)
    all_runs = {}
    for slug, reader, inputs in collections_for(product, args.workspace):
        source = Source(args.workspace)
        vibe, rows, details = reader(source, *inputs)
        stats = summary(source, vibe, rows, details)
        if stats["admitted"] != details["declared_selected"]:
            raise ValueError(f"{slug}: failed to account for all admitted teachers")
        stats["manifests"] = source.manifests
        stats["verified_media_count"] = len(source.media)
        stats["verified_media_set_sha256"] = digest(sorted(source.media))
        all_runs[slug] = stats

    base = dict(workstream="R5", pr=None, kind="retained", product_repo="HyperGAN/"+args.clone.name,
                inventory_commit=git("rev-parse","HEAD"), command=shlex.join([sys.executable,*sys.argv]),
                repo_sha=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pr_head_sha=None, test_file=None, seeds=[], junit=None, exit_code=0,
                started_at=STARTED, env=dict(python=platform.python_version(), device="cpu",host=platform.node()))
    reports = {"inventory": dict(
        tracked_json_count=len(tracked), tracked_collection_files=progress,
        tracked_collection_count=len(progress), tracked_bound_judgments=judgments,
        retained_manifest_count=len(all_runs),
        runs={s: {k: v for k, v in x.items() if k not in ("c1", "c2", "c3", "c4")}
              for s, x in all_runs.items()})}
    for check in ("c1", "c2", "c3", "c4"):
        reports[check] = {s: x[check] for s, x in all_runs.items()}
    hashes = {k: sha256(json.dumps(v, sort_keys=True, allow_nan=False).encode()).hexdigest()
              for k, v in reports.items()}
    # Each inventory/check receipt below describes the same read-only command.
    # This is the command's entire stdout log, including its final newline.
    log = [f"{product} {check} {value}" for check, value in hashes.items()]
    stdout = "\n".join(log) + "\n"
    print(stdout, end="")
    seconds = round(time.monotonic() - START_TIME, 3)
    for check, measurements in reports.items():
        result = base | dict(check=check, metrics=measurements, metrics_sha256=hashes[check],
                             log_sha256=sha256(stdout.encode()).hexdigest(), log_tail=log,
                             wall_seconds=seconds, inventory=f"retained-{product}-inventory.json",
                             notes="Runtime data are identified by the inventory's manifest and media digests. The inventory_commit identifies the separate scanned product checkout.")
        file = args.output / f"retained-{product}-{check}.json"
        file.write_text(json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    START_TIME = time.monotonic()
    STARTED = datetime.now(timezone.utc).isoformat()
    main()
