"""Read the pinned T1 records without loading weights, rendering or scoring new audio."""

import argparse
import hashlib
import itertools
import json
import math
import re
import statistics
import subprocess

PIN = "9c43637873c36b17a7628896533237c5ef0f05a6"


def read(path):
    return subprocess.check_output(["git", "show", f"{PIN}:{path}"])


def unipolar(board):
    runs = board["runs"]
    groups = {}
    gates = board["gates"]
    for row in runs:
        key = row["arm"], row["steps"]
        case = row["cell"], row["seed"]
        members = groups.setdefault(key, {})
        assert case not in members
        members[case] = row
        expected = (row["cover"] >= gates["cover_min"]
                    and row["off_caption"] <= gates["off_caption_max"]
                    and row["neu_hold"] >= gates["neu_hold_min"])
        assert row["hit"] == expected
    cases = set(itertools.product(board["cells"], board["seeds"]))
    assert set(groups) == set(itertools.product(board["arms"], board["budgets"]))
    output = {}
    for (arm, steps), members in groups.items():
        assert set(members) == cases
        rows = list(members.values())
        hits = sum(row["hit"] for row in rows)
        saved = board["arms"][arm]["budgets"][str(steps)]
        assert saved["hits"] == f"{hits}/{len(rows)}"
        assert saved["pass"] == (hits == len(rows))
        assert math.isclose(saved["mean_cover"], statistics.mean(r["cover"] for r in rows))
        assert saved["min_hold"] == min(r["neu_hold"] for r in rows)
        assert saved["max_off"] == max(r["off_caption"] for r in rows)
        # The legacy board includes optimizer and formulation variants. Report
        # only the unchanged reference and single architecture or rate changes.
        if arm in ("uni_locked", "d15", "lr2x", "n32", "slowprior"):
            output.setdefault(arm, {})[steps] = {
                "hits": hits,
                "cover_mean_by_seed": [statistics.mean(members[c, s]["cover"] for c in board["cells"])
                                       for s in board["seeds"]],
            }
    return {"rows_checked": len(runs), "groups": len(groups), "seeds": board["seeds"],
            "cells": board["cells"], "arms": output}


def stability(board):
    native = board["native_verification"]
    assert native["verified"]
    return {"native_source": board["native_source"],
            "recorded_runs": [{k: r[k] for k in ("run", "completed", "weights_sha256")}
                              for r in native["runs"]],
            "matched_rate_replays": [{k: r[k] for k in ("name", "steps", "g_lr", "d_lr")}
                                     for r in board["matched_rate_replays"]]}


def listening(study, session):
    assert "rows 2/3" in study and "seeds 1709/2903" in study
    assert "Same lyrics and same seed." in session and "seed: 7" in session
    table = "\n".join(line for line in session.splitlines() if line.startswith("|"))
    clips = re.findall(r"`([^`]+\.wav)`", table)
    assert len(clips) == 7 and len(set(clips)) == 7
    return {"separate_records": True, "release_audit_rows": [2, 3],
            "release_audit_seeds": [1709, 2903], "energy_lm_v3_session_seed": 7,
            "energy_lm_v3_clip_names": clips}


def main():
    paths = {
        "unipolar": ["docs/unipolar-gan-sweep/scoreboard.json"],
        "gan-stability": ["docs/yue2-gan-stability-audit.json"],
        "listening-studies": ["analysis/uni16_release_audit_20260914/README.md",
                              "eval/listen/energy-v3-lm-20s/LISTEN.md"],
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=paths)
    family = parser.parse_args().family
    files = {p: read(p) for p in paths[family]}
    if family == "listening-studies":
        metrics = listening(*(s.decode() for s in files.values()))
    else:
        board = json.loads(next(iter(files.values())))
        metrics = unipolar(board) if family == "unipolar" else stability(board)
    print(json.dumps({"source_revision": PIN, "source_sha256": {
        p: hashlib.sha256(content).hexdigest() for p, content in files.items()},
        "metrics": metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
