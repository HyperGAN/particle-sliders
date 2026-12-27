"""Measure how often the direct color transfer survives a game fit on charts."""

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import (
    confirm,
    confirm_readout,
    output_votes,
    positive,
    positive_game,
    positive_readout,
    readout,
    votes,
)

DESIGN = readout.Panel(
    "distill", "heldout", confirm.CELLS, positive_game.table, include_fast=True
)
BENCHMARKS = (*positive_game.PAIRED, positive_game.EXACT)
GAMES = [("distill", a) for a in positive.ARMS] + list(BENCHMARKS)
DIRECT = ["positive/" + a for a in positive_game.GRADED]


def retained(rows, plans):
    def key(r):
        return r["block"], r["effect"], r["target"]

    selected = [r for r in rows if r["target"] in plans]
    direct = votes.distinct(
        [(key(r), r["visible"]) for r in selected if r["arm"] == "positive"]
    )
    require(
        len(direct) == len(plans) * len({(r["block"], r["effect"]) for r in rows}),
        "missing direct cases",
    )
    all_three = {k for k, v in direct.items() if v}
    seeds = []
    for j in range(3):
        fitted = votes.distinct(
            [
                (key(r), r["visible"])
                for r in selected
                if r["arm"] == "distill" and int(r["seed"]) % 10 == j
            ]
        )
        require(fitted.keys() == direct.keys(), "unmatched game fit")
        all_three.intersection_update(k for k, v in fitted.items() if v)
        seeds.append(
            {
                "wins": sum(fitted[k] > v for k, v in direct.items()),
                "losses": sum(fitted[k] < v for k, v in direct.items()),
            }
        )
    n = 3 * len(direct)
    w, l = (sum(seed[k] for seed in seeds) for k in ("wins", "losses"))
    return {
        "direct": sum(direct.values()),
        "maps": len(direct),
        "all_three": len(all_three),
        "by_seed": seeds,
        "comparisons": n,
        "wins": w,
        "losses": l,
        "passes": 10 * (w + l) <= n and 20 * abs(w - l) <= n,
    }


def paired_available(rows, plan, base):
    """Condition only on having a paired map. Missing challengers still fail."""

    def block(key):
        return votes.distinct(
            [
                ((r["block"], r["effect"], r["seed"]), r)
                for r in rows
                if (r["arm"], r["target"]) == key
            ]
        )

    left, right = block(("distill", plan)), block(base)
    require(left.keys() == right.keys() and left, "unmatched trials")
    kept = [k for k, r in right.items() if int(r["teachers"]) == COUNT]
    a = [left[k]["visible"] for k in kept]
    b = [right[k]["visible"] for k in kept]
    return {
        "all": readout.compare(rows, ("distill", plan), base),
        "paired_available": {
            "attempts": len(kept),
            "distill": sum(a),
            "paired": sum(b),
            "wins": sum(x > y for x, y in zip(a, b, strict=True)),
            "losses": sum(x < y for x, y in zip(a, b, strict=True)),
        },
    }


def summary(rows):
    scores = {}
    count = len({(r["effect"], r["block"]) for r in rows})
    for arm, target in GAMES:
        chosen = [r for r in rows if (r["arm"], r["target"]) == (arm, target)]
        require(len(chosen) == 3 * count, "incomplete game trials")
        scores[arm + "/" + target] = readout.totals(chosen)
    return {
        "games": scores,
        "direct": positive_readout.totals(rows, DIRECT),
        "retained": {t: retained(rows, (t,)) for t in positive_game.GRADED}
        | {"both": retained(rows, positive_game.GRADED)},
        "against_paired": {
            plan: {
                "/".join(base): paired_available(rows, plan, base)
                for base in positive_game.PAIRED
            }
            for plan in positive_game.GRADED
        },
    }


def verify_previous(rows, source):
    """Recompute all comparator outcomes on the same raw pixels."""
    previous = {
        tuple(row[:6]): row
        for name in ("charts", "positive")
        for row in votes.records(source / f"{name}.csv", readout.OUTCOMES)
        if (name == "positive" and row[2] == "positive")
        or (name == "charts" and row[4] == "stock" and tuple(row[2:4]) in BENCHMARKS)
    }
    for r in rows:
        if r["arm"] == "distill":
            continue
        values = [str(r[k]) for k in readout.OUTCOMES]
        require(previous.get(tuple(values[:6])) == values, "different prior output")


def evaluate(out, source, parts=None):
    rows, checks = readout.scored(out, source, parts, DESIGN)
    verify_previous(rows, source)
    result = {
        "controls": checks,
        "maps": positive_game.MAPS,
        "chart": positive_game.charts.SHA256,
        "all": summary(rows),
        "styles": {
            e: summary([r for r in rows if r["effect"] == e]) for e in DESIGN.styles
        },
    }
    result["screen_passes"] = all(
        r["retained"]["both"]["passes"] for r in result["styles"].values()
    )
    if out is not None:
        study.dump(out / "distill.json", result)
    return result


def decision(data, visual):
    exact = "/".join(positive_game.EXACT)
    paired = ["/".join(b) for b in positive_game.PAIRED]
    full, ungraded, suffix, neutral = ["distill/" + a for a in positive.ARMS]
    styles = {}
    for e in DESIGN.styles:
        scores = data["styles"][e]["games"]
        images = visual["styles"][e]

        def preserved(left, right, *, strict=False, scores=scores, images=images):
            return scores[left]["visible"] >= scores[right]["visible"] + int(
                strict
            ) and images[left]["useful"] >= images[right]["useful"] + int(strict)

        flags = {
            "doses": all(
                t["working"] == (float(a) == 1.0)
                for a, t in data["controls"][e].items()
            ),
            "clean": scores[exact]["visible"] >= 9 and images[exact]["useful"] >= 24,
            "identity": images["identity/zero"]["useful"] <= 4,
            "grading": preserved(full, ungraded),
            "savings": preserved(suffix, full),
        }
        for arm in (full, suffix):
            flags[arm] = {
                "works": scores[arm]["visible"] >= 9 and images[arm]["useful"] >= 24,
                "specific": scores[arm]["other"] == 0,
                "paired": all(preserved(arm, k) for k in paired),
                "neutral": preserved(arm, neutral, strict=True),
            }
        styles[e] = flags
    total = data["all"]["games"]

    def exceeds(plan, controls):
        return all(total[plan]["visible"] > total[k]["visible"] for k in controls)

    checks = {
        plan: exceeds(plan, paired)
        and all(
            s["doses"] and s["clean"] and s["identity"] and all(s[plan].values())
            for s in styles.values()
        )
        for plan in (full, suffix)
    }
    return {
        "styles": styles,
        "passes": checks[full],
        "grade_credited": checks[full]
        and exceeds(full, [ungraded])
        and all(s["grading"] for s in styles.values()),
        "suffix_passes": checks[full]
        and checks[suffix]
        and all(s["savings"] for s in styles.values()),
    }


def audit(out, source):
    data = evaluate(None, source)
    require(archive.read(source / "distill.json") == data, "changed trained estimates")
    visual = output_votes.evaluate(source, DESIGN)
    study.dump(
        out / "distill-audit.json",
        {
            "visual": visual,
            "fusion_sha256": confirm_readout.checked_fusion(source, DESIGN),
            "decision": decision(data, visual),
        },
    )


if __name__ == "__main__":
    confirm_readout.run(__doc__, DESIGN, evaluate, audit)
