"""Compare reference fidelity and reader judgments on identical input subjects."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, donor_check, moonprint, simulate, votes
from . import moonprint_readout as check


def upper(errors, n):
    """One-sided Clopper-Pearson upper bound for a small binomial count."""
    require(0 <= errors <= n <= 64 and n > 0, "bad disagreement count")
    if errors == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        p = (lo + hi) / 2
        cdf = sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(errors + 1))
        if cdf > 0.05:
            lo = p
        else:
            hi = p
    return hi


def marks(panel, methods, path):
    ids = check.assign(panel, methods)
    ballots = votes.readings(path, set(ids.values()))
    results = {}
    for name in methods:
        yes = np.asarray(
            [
                [ballots[ids[i, name]][r]["useful"] for r in votes.READERS]
                for i in check.SCENES
            ]
        )
        results[name] = np.column_stack([yes, yes.sum(1) >= 2])
    return results


def counts(flags):
    return {
        "readers": flags[:, :3].sum(0).tolist(),
        "majority": int(flags[:, 3].sum()),
        "vote_counts": np.bincount(flags[:, :3].sum(1), minlength=4).tolist(),
    }


def compare(first, second):
    require(
        first.shape == second.shape == (64, 4), "expected three readers and majority"
    )
    return {
        name: np.sum(value, axis=0).tolist()
        for name, value in (
            ("both", first & second),
            ("neither", ~first & ~second),
            ("first_only", first & ~second),
            ("second_only", second & ~first),
        )
    }


def repeat(source, panel, current):
    """The reader letters have no correspondence across panels."""
    require(
        check.receipt(source, source) == archive.read(source / check.LINK),
        "stale first audit",
    )
    previous = check.checked(source)[2]
    old = marks(previous, check.INSPECT, source / check.VOTES)

    def pixels(data, key):
        return [row[key] for row in data["source"]["pixels"]]

    results = {}
    for k in sorted(old.keys() & current.keys()):
        require(
            pixels(previous, k) == pixels(panel, k),
            "changed pixels on a repeated control",
        )
        results[k] = {
            "first": counts(old[k]),
            "second": counts(current[k]),
            "paired_majority": {
                key: v[3] for key, v in compare(old[k], current[k]).items()
            },
        }
    require(set(results) == {"exact", "shared", "identity"}, "wrong shared controls")
    return results


def diagnostics(data):
    rows, _, panel, _, moments = data
    energy = [r["energy"]["cyan"] for r in panel["rows"]]
    result = {}
    for j, (case, learner, seed, _) in enumerate(rows):
        if seed == moonprint.SEEDS[0] or (
            learner == "fast" and case.target == "approved"
        ):
            name = "fast_approved" if learner == "fast" else case.target
            good, gain, spill, strong = color.displayed(
                energy, *np.asarray(moments[str(j)]).T
            )
            require(strong.any(), "no scorable images")
            result[name] = {
                "passing": int(good.sum()),
                "strong": int(strong.sum()),
                "median_dose": float(np.median(gain[strong])),
                "median_spill": float(np.median(spill[strong])),
            }
    return result


def bank_results(source, bank):
    kind = f"donors-{bank}-votes"
    require(
        donor_check.receipt(source, source, kind)
        == archive.read(source / (kind + ".json")),
        "stale donor audit",
    )
    data = donor_check.checked(source, bank)
    current = marks(data[2], donor_check.INSPECT, source / (kind + ".csv"))
    v = compare(current["fast_approved"], current["approved"])
    identical = sum(
        row["fast_approved"] == row["approved"] for row in data[2]["source"]["pixels"]
    )
    n = v["first_only"][3] + v["second_only"][3]
    require(n <= 64 - identical, "different votes for a shared display")
    bound = upper(n, 64)
    info = {
        "methods": {name: counts(r) for name, r in current.items()},
        "fast_vs_game": v,
        "identical_displays": identical,
        "majority_disagreements": n,
        "upper95": bound,
        "within_five_points": bound <= 0.05,
        "reference": diagnostics(data),
    }
    if bank == "anima":
        info["repeat"] = repeat(source, data[2], current)
    return info


def evaluate(source):
    return {bank: bank_results(source, bank) for bank in donor_check.BANKS}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    study.dump(args.out / "print-agreement.json", evaluate(args.source))
