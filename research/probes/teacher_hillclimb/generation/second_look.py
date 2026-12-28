"""Audit low quality scores separately from failed match. Never admit a pair."""

import argparse
from pathlib import Path

from .. import archive, paired, study, transfer
from ..archive import require
from ..policy import COUNT
from . import anima, evening, supply
from .simulate import DATA

GROUPS = ("valid", "quality", "both")
REVIEWER = ("r",)


def bucket(row):
    """Use only the historical measurements to form an inspection queue."""
    stage = supply.admission(row)
    if stage in ("valid", "floor"):
        return "valid"
    if stage == "gain":
        require(row["quality"] < 0.5, "unexpected match-only rejection")
        return "quality" if row["matched"] >= 0.5 else "both"
    return None


def breakdown(index, good):
    """Each index maps a local trial ID to (authored prompt ID, group)."""
    prompts = {k: v[0] for k, v in index.items()}

    def hits(cells):
        return {prompts[k] for k in good.intersection(cells)}

    permitted = hits({k for k, v in index.items() if v[1] == "valid"})
    record = {}
    for group in GROUPS:
        pairs = {k for k, v in index.items() if v[1] == group}
        useful = hits(pairs)
        record[group] = {
            "options": len(pairs),
            "useful": len(pairs & good),
            "useful_prompts": len(useful),
            "additional_prompts": len(useful - permitted),
            "ceiling_with_valid": min(COUNT, len(permitted | useful)),
        }
    return record


def failed_checks(row):
    """Reproduce the four quality terms at the archived 0.30 damage span."""
    a, b = row["off_broken"], row["broken"]
    tests = {
        "off": 1 - a,
        "on": 1 - b,
        "increase": max(0.0, 1.0 - max(0.0, b - a) / 0.30),
        "match": row["matched"],
    }
    require(min(tests.values()) == row["quality"], "different quality formula")
    return "+".join(k for k, value in tests.items() if value < 0.5)


def components(source):
    """Retrospective explanation of flags. No decisions use the evaluation votes."""
    rows = archive.load()
    gates = {transfer.key(r): failed_checks(r) for r in rows}
    keys = supply.sets(rows)
    rejected = keys["gain"] - keys["valid"]
    masks = {
        k: {x for x in rejected if gates[x] == k}
        for k in sorted({gates[x] for x in rejected})
    }
    require(
        "" not in masks and not any(gates[x] for x in keys["valid"]), "bad quality mask"
    )
    tables = paired.load(keys["all"], source / "supply-votes.csv", readers=supply.ROLES)
    results = {}
    for name, roles in (("majority", supply.ROLES), ("both_new", supply.ROLES[:2])):
        refs = supply.reference(tables, roles, 2)
        groups = {}
        for reason, pool in masks.items():
            visible = keys["valid"] | pool
            good = refs["useful"] & visible
            slots = sum(
                min(COUNT, len(supply.scenes({x for x in good if x[0] == v})))
                for v, _ in anima.pools(rows)
            )
            groups[reason] = {
                "options": len(pool),
                **{field: len(pool & hits) for field, hits in refs.items()},
                "ceiling_with_valid": slots,
            }
        results[name] = groups
    return {"verified": len(rows), "threshold": 0.5, "span": 0.30, **results}


def historical(source):
    rows = archive.load()
    keys = {transfer.key(r) for r in rows}
    labels = paired.load(keys, source / "supply-votes.csv", readers=supply.ROLES)
    require(all(r["quality"] <= r["matched"] for r in rows), "score order changed")
    concepts = {
        v: {transfer.key(r): (r["scene"], bucket(r)) for r in group}
        for v, group in anima.pools(rows)
    }

    def summarize(good):
        groups = {v: breakdown(x, good) for v, x in concepts.items()}
        total = {
            k: {
                name: sum(t[k][name] for t in groups.values())
                for name in next(iter(groups.values()))[k]
            }
            for k in GROUPS
        }
        return {"total": total, "concepts": groups}

    return {
        "majority": summarize(anima.approved(labels)),
        "both_new": summarize(anima.approved({k: labels[k] for k in "uv"})),
    }


def evening_index():
    return {
        ("light", r["start"], r["option"]): (r["prompt"], bucket(r))
        for r in evening.load()
        if r["measured"] and bucket(r) is not None
    }


def referred(index, path):
    """Read a single complete review, without access to the reference."""
    labels = paired.load(set(index), path, readers=REVIEWER)
    return sorted([list(q) for q in anima.approved(labels, minimum=1)])


def audit(index, forwarded, reference):
    """Review status is diagnostic. There is no training selection here."""
    offer = {tuple(q) for q in forwarded}
    require(len(offer) == len(forwarded) and offer <= index.keys(), "invalid referrals")
    require(
        set(reference) == set(paired.READERS)
        and all(t.keys() == index.keys() for t in reference.values())
        and all(k[1] in GROUPS for k in index.values()),
        "wrong comparison",
    )
    majority = anima.approved(reference)
    confirmed = offer & majority
    valid = {p for k, (p, g) in index.items() if g == "valid" and k in majority}
    all_results = {}
    for g, summary in breakdown(index, majority).items():
        group = {k for k, (p, name) in index.items() if name == g}
        prompts = {index[k][0] for k in confirmed & group}
        all_results[g] = {
            **summary,
            "reviewer": len(offer & group),
            "confirmed": len(confirmed & group),
            "confirmed_prompts": len(prompts),
            "confirmed_new_prompts": len(prompts - valid),
            "ceiling_after_referrals": min(COUNT, len(valid | prompts)),
            "unanimous": len(group & anima.approved(reference, minimum=3)),
            "individual": {
                role: sum(table[k]["useful"] for k in group)
                for role, table in reference.items()
            },
        }
    flags = all_results["quality"]
    return {
        "groups": all_results,
        "human_audit": (
            flags["confirmed_prompts"] >= 5
            and 4 * flags["confirmed"] >= 3 * flags["reviewer"]
        ),
    }


def review(source, *, lock_only=False):
    index = evening_index()
    choices = referred(index, source / "light-selector.csv")
    if lock_only:
        return choices
    require(choices == archive.read(source / "light-lock.json"), "different referrals")
    labels = paired.load(set(index), source / "light-reference.csv")
    return audit(index, choices, labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("history", "components", "select", "evaluate")
    )
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "history":
        study.dump(args.out / "overlap.json", historical(args.source))
    elif args.stage == "components":
        study.dump(args.out / "components.json", components(args.source))
    elif args.stage == "select":
        study.dump(args.out / "light-lock.json", review(args.source, lock_only=True))
    else:
        study.dump(args.out / "light.json", review(args.source))
