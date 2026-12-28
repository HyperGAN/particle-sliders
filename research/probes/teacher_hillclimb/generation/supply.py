"""Hindsight ceilings on the 702 recorded Anima options. No training decisions."""

import argparse
from collections import Counter
from pathlib import Path

from .. import archive, paired, policy, study, transfer
from ..archive import require
from . import anima
from .simulate import DATA

ROLES = ("u", "v", "w")
STAGES = ("floor", "valid", "gain", "structure", "ambiguous", "all")
REASONS = {
    "gain": "quality_or_match",
    "structure": "neutral_or_gain",
    "ambiguous": "ambiguous_structure",
    "all": "failed_structure",
}


def admission(row):
    """First count that can contain this proposal. This never changes validity."""
    structure = {row["baseline_structure"], row["candidate_structure"]}
    require(structure <= {"pass", "fail", "ambiguous"}, "unexpected structure verdict")
    if "fail" in structure:
        return "all"
    if "ambiguous" in structure:
        return "ambiguous"
    if row["original"] > 0.35 or row["boss"] <= row["original"]:
        return "structure"
    if min(row["quality"], row["matched"]) < 0.5:
        return "gain"
    return "floor" if row["eligible"] else "valid"


def sets(rows):
    entries = {transfer.key(r): admission(r) for r in rows}
    require(len(entries) == len(rows), "duplicate proposal")
    pools = {}
    previous = set()
    for label in STAGES:
        previous = previous | {
            item for item, stage in entries.items() if stage == label
        }
        pools[label] = previous
    for label, field in (("floor", "eligible"), ("valid", "valid")):
        require(
            {transfer.key(r) for r in rows if r[field]} == pools[label],
            "mismatched admission masks",
        )
    return pools


def scenes(keys):
    return {item[:2] for item in keys}


def limits(pools, good):
    previous = 0
    record = {}
    for label, pool in pools.items():
        hits = pool & good
        distinct = scenes(hits)
        count = Counter(v for v, _ in distinct)
        slots = sum(min(policy.COUNT, n) for n in count.values())
        record[label] = {
            "options": len(pool),
            "useful": len(hits),
            "useful_scenes": len(distinct),
            "ceiling": slots,
            "added": slots - previous,
        }
        previous = slots
    kept = record["valid"]["ceiling"]
    best = record["all"]["ceiling"]
    return {
        "stages": record,
        "potential_beyond_valid": best - kept,
        "missing_from_all": len({k[0] for k in pools["all"]}) * policy.COUNT - best,
    }


def reference(labels, roles, minimum):
    def yes(field):
        return anima.approved(
            {r: labels[r] for r in roles}, field=field, minimum=minimum
        )

    result = {f: yes(f) for f in ("effect", "match", "intact", "useful")}
    result["preserved"] = {
        item
        for item in labels[roles[0]]
        if sum(labels[r][item]["match"] and labels[r][item]["intact"] for r in roles)
        >= minimum
    }
    return result


def audit(rows, labels, prior):
    pools = sets(rows)
    all_keys = pools["all"]
    results = {}
    previous = dict(zip(STAGES[1:], STAGES[:-1], strict=True))
    for name, roles, min_votes in (("majority", ROLES, 2), ("both_new", ROLES[:2], 2)):
        passes = reference(labels, roles, min_votes)
        good = passes["useful"]

        def category(items, ok=passes):
            return {
                "options": len(items),
                "scenes": len(scenes(items)),
                **{k: len(items & v) for k, v in ok.items()},
                "useful_scenes": len(scenes(items & ok["useful"])),
                "missing_from_valid": len(
                    scenes(items & ok["useful"]) - scenes(pools["valid"] & ok["useful"])
                ),
            }

        results[name] = {
            **limits(pools, good),
            "categories": {
                "valid": category(pools["valid"]),
                **{
                    reason: category(pools[stage] - pools[previous[stage]])
                    for stage, reason in REASONS.items()
                },
            },
        }
    for r in ROLES:
        good = {i for i in all_keys if labels[r][i]["useful"]}
        results[r] = limits(pools, good)
    unanimous = anima.approved(labels, minimum=3)
    results["unanimous"] = limits(pools, unanimous)
    results["split"] = len((anima.approved(labels, minimum=1) - unanimous) & all_keys)
    results["readings_with_unknowns"] = sum(
        t[i]["unknown"] for t in labels.values() for i in all_keys
    )
    valid = pools["valid"]
    before = prior & valid
    after = anima.approved(labels) & valid
    results["agreement_with_previous"] = {
        "both": len(before & after),
        "neither": len(valid - before - after),
        "previous_only": len(before - after),
        "new_only": len(after - before),
    }
    return results


def evaluate(source):
    rows = archive.load()
    pools = sets(rows)
    prior = anima.approved(paired.load(pools["valid"], source / "anima-votes.csv"))
    labels = paired.load(pools["all"], source / "supply-votes.csv", readers=ROLES)
    result = audit(rows, labels, prior)
    concepts = {v: audit(items, labels, prior) for v, items in anima.pools(rows)}
    for ref in ("majority", "both_new", "unanimous", *ROLES):
        for k in STAGES:
            total = result[ref]["stages"][k]
            require(
                all(
                    total[f] == sum(c[ref]["stages"][k][f] for c in concepts.values())
                    for f in total
                ),
                "nonadditive ceilings",
            )
    return {
        "overall": result,
        "concepts": concepts,
        "audit_quality_or_match": all(
            result[r]["stages"]["gain"]["added"] >= 5 for r in ("majority", "both_new")
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.dump(args.out / "supply.json", evaluate(args.source))
