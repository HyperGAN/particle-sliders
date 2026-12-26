"""Compare shared print palettes and collection costs at raw strength."""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import decoder, output_votes, palette, readout, simulate, votes

CASES = (("clean", "exact"),) + tuple(
    (a, t) for a in decoder.COMMON for t in ("direct", "palette", *decoder.ESTIMATES)
)
VISUAL = ["identity/zero", *("/".join(k) for k in CASES)]
PAIRS = {
    "minimum_vs_agreement": (("minimum", "shared"), ("agreement", "shared")),
    "middle_vs_agreement": (("middle", "shared"), ("agreement", "shared")),
    "middle_consensus_vs_agreement": (
        ("middle", "consensus"),
        ("agreement", "consensus"),
    ),
    **{
        f"{a}_consensus_vs_{t}": ((a, "consensus"), (a, t))
        for a in decoder.COMMON
        for t in ("consensus_neutral", "direct", "shared")
    },
    "shared_vs_palette": (("agreement", "shared"), ("agreement", "palette")),
    "minimum_palette_vs_direct": (("minimum", "palette"), ("minimum", "direct")),
    **{
        f"{a}_vs_neutral": ((a, "shared"), (a, "shared_neutral"))
        for a in decoder.COMMON
    },
}


def trials(rows, teachers):
    """Check each expected attempt, including losses from unfilled collections."""
    pending = {
        (b, e, a, t, learner, "" if seed is None else str(seed))
        for b, e in votes.CELLS
        for a, t in CASES
        for learner, seed in decoder.Case(b, e, a, t, ()).attempts()
    }
    selections = {}
    result = []
    for row in rows:
        key = tuple(row[k] for k in decoder.HEAD[:6])
        b, e, a, t = key[:4]
        if (a, t) not in CASES:
            continue
        require(key in pending, "unexpected or repeated trial")
        pending.remove(key)
        n = int(row["teachers"])
        if a == "clean":
            require(n == COUNT, "incomplete clean control")
        else:
            arms = teachers["cells"][f"{b}/{e}"]["arms"]
            require(
                0 <= n <= COUNT
                and all(arms[p]["selected"] == n for p in decoder.COMMON),
                "different teacher count",
            )
        digest = row["selection"]
        require(
            digest and selections.setdefault((b, e, a), digest) == digest,
            "different selection",
        )
        v, other = int(row["visible"]), int(row["other"])
        require(v in (0, 1) and 0 <= other < len(palette.PRINTS), "invalid outcome")
        require(n == COUNT or not (v or other), "unfilled fit got credit")
        result.append(dict(row, visible=v, other=other))
    require(not pending, "missing trial")
    return result


def numerical(rows):
    paired = {}
    for name, (left, right) in PAIRS.items():
        diff = readout.compare(rows, left, right)
        paired[name] = {k: diff[k] for k in ("wins", "losses", "ties")}
        paired[name]["delta"] = diff["wins"] - diff["losses"]
    groups = {
        "/".join(k): [r for r in rows if (r["arm"], r["target"]) == k] for k in CASES
    }
    return {
        "attempts_per_case": len(groups["clean/exact"]),
        **{
            f: {k: sum(r[f] for r in group) for k, group in groups.items()}
            for f in ("visible", "other")
        },
        "paired": paired,
    }


def gates(styles, overall, checks):
    """Only the stock game has a visual check. Silver cannot show specificity."""
    clean = {}
    for learner in ("stock", "fast"):
        clean[learner] = {}
        for e, group in styles.items():
            raw = group[learner]
            clean[learner][e] = (
                checks["pilot"]
                and all(
                    checks["controls"][e][str(d)]["working"] == (d == 1)
                    for d in readout.DOSES
                )
                and raw["visible"]["clean/exact"] == raw["attempts_per_case"]
                and not raw["other"]["clean/exact"]
            )

    def signal(arm, target):
        key, control = f"{arm}/{target}", f"{arm}/{target}_neutral"
        tinted = {}
        for e in ("sepia", "cyan"):
            raw = styles[e]["stock"]["visible"]
            visual = styles[e]["visual_useful"]
            tinted[e] = {
                "clean": clean["stock"][e],
                "four_of_six": raw[key] >= 4,
                "beats_neutral": raw[key] > raw[control],
                "visual_beats_neutral": visual[key] > visual[control],
            }
        specific = overall["stock"]["other"][key] == 0
        clean_ok = all(clean["stock"].values())
        return {
            "all_clean": clean_ok,
            "tinted": tinted,
            "no_wrong_style": specific,
            "passes": specific
            and (target == "shared" or clean_ok)
            and all(all(v.values()) for v in tinted.values()),
        }

    def saving(plans, arm, contrast):
        conditions = {
            "both_plans_pass": plans["agreement"]["passes"] and plans[arm]["passes"],
            "all_clean": all(clean["stock"].values()),
            "within_budget": overall["mean_renders"][arm] <= 76.8,
            "no_net_loss": overall["stock"]["paired"][contrast]["delta"] >= 0,
            "loss_limit": all(
                s["stock"]["paired"][contrast]["losses"] <= 1 for s in styles.values()
            ),
        }
        return {**conditions, "passes": all(conditions.values())}

    plans = {a: signal(a, "shared") for a in decoder.COMMON}
    common = {a: signal(a, "consensus") for a in decoder.COMMON}
    return {
        "clean": clean,
        "stock": plans,
        "cost": saving(plans, "minimum", "minimum_vs_agreement"),
        "consensus": common,
        "middle_shared": saving(plans, "middle", "middle_vs_agreement"),
        "middle_consensus": saving(common, "middle", "middle_consensus_vs_agreement"),
    }


def evaluate(source):
    checks, visual, teachers = (
        archive.read(source / name)
        for name in ("color.json", "color-audit.json", "print-audit.json")
    )
    rows = trials(
        (
            dict(zip(readout.OUTCOMES, fields, strict=True))
            for fields in votes.records(source / "color.csv", readout.OUTCOMES)
        ),
        teachers,
    )

    def panel(cells):
        subset = [r for r in rows if (r["block"], r["effect"]) in cells]
        keys = [f"{b}/{e}" for b, e in cells]

        def cost(a):
            return sum(teachers["renders"][f"{k}/{a}"] for k in keys) / len(keys)

        return {
            "mean_renders": {a: cost(a) for a in decoder.COMMON},
            "teacher_slots": COUNT * len(keys),
            **{
                f: {
                    a: sum(teachers["cells"][k]["arms"][a][f] for k in keys)
                    for a in decoder.COMMON
                }
                for f in ("selected", "useful")
            },
            "visual_slots": len(output_votes.SCENES) * len(keys),
            **{
                f"visual_{f}": {
                    a: sum(visual["cells"][k][a][f] for k in keys) for a in VISUAL
                }
                for f in ("judged", "useful")
            },
            "fast": numerical([r for r in subset if r["learner"] == "fast"]),
            "stock": numerical([r for r in subset if r["learner"] == "stock"]),
        }

    cells = {f"{b}/{e}": panel([(b, e)]) for b, e in votes.CELLS}
    for group in cells.values():
        cost = group["mean_renders"]
        require(
            cost["agreement"] == 96 and 64 <= cost["minimum"] <= cost["middle"] <= 96,
            "invalid collection cost",
        )
        require(
            all(
                0 <= group["useful"][a] <= group["selected"][a] for a in decoder.COMMON
            ),
            "invalid teacher audit",
        )
        for case, n in group["visual_judged"].items():
            count = group["selected"].get(case.split("/")[0], COUNT)
            require(
                n == (group["visual_slots"] if count == COUNT else 0)
                and 0 <= group["visual_useful"][case] <= n,
                "incomplete visual audit",
            )
    styles = {e: panel([k for k in votes.CELLS if k[1] == e]) for e in palette.PRINTS}
    overall = panel(votes.CELLS)
    return {
        "gates": gates(styles, overall, checks),
        "overall": overall,
        "styles": styles,
        "cells": cells,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "shared.json", evaluate(args.source))
