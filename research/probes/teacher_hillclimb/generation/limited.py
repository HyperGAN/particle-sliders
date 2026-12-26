"""Keep any incumbent until two inspected bits justify a swap."""

import argparse
from pathlib import Path

from .. import archive, paired, study, transfer
from ..archive import require
from ..policy import COUNT
from . import anima, inspect_pairs, supply
from .simulate import DATA

LIMITS = (0, 8, 16, 32, None)


def select(rows, read, budget=COUNT):
    """Only read a prefix. Fill missing votes conservatively, without callbacks."""
    require(budget is None or type(budget) is int and budget >= 0, "invalid limit")
    original, priority = inspect_pairs.order(rows)
    seen = {}

    def review(k):
        if budget is not None and len(seen) >= budget:
            return k in original
        seen[k] = read(k)
        return seen[k]

    chosen, _ = inspect_pairs.inspect(rows, review)
    require(
        len(chosen) == len({k[1] for k in chosen}) == COUNT
        and set(chosen) <= set(priority)
        and all(seen.get(k) is True for k in set(chosen) - set(original))
        and all(seen.get(k) is False for k in set(original) - set(chosen)),
        "uncertified change",
    )
    return chosen, tuple(seen)


def freeze(source):
    valid = [r for r in archive.load() if r["valid"]]
    keys = {transfer.key(r) for r in valid}
    s = paired.load(keys, source / "anima-selector.csv", readers=("s",))["s"]

    def review(k):
        return s[k]["useful"]

    result = {}
    for name, pool in anima.pools(valid):
        full, all_checks = inspect_pairs.inspect(pool, review)
        choices = {}
        for n in LIMITS:
            items, checks = select(pool, review, n)
            require(checks == all_checks[:n], "unexpected readings")
            if len(checks) == len(all_checks):
                require(items == full, "different complete review")
            choices["full" if n is None else str(n)] = {
                "selected": [list(k[1:]) for k in items],
                "checked": [list(k[1:]) for k in checks],
            }
        result[name] = choices
    return result


def summarize(lock, good):
    def scores(name, choices):
        def pick(b):
            return {(name, *k) for k in choices[b]["selected"]}

        original = pick("0")
        result = {}
        for b, selection in choices.items():
            chosen = pick(b)
            gained, lost = (chosen - original) & good, (original - chosen) & good
            result[b] = {
                "checks": len(selection["checked"]),
                "useful": len(chosen & good),
                "changed": len(chosen - original),
                "gained": len(gained),
                "lost": len(lost),
                "net": len(gained) - len(lost),
            }
        return result

    groups = {name: scores(name, choices) for name, choices in lock.items()}
    first = next(iter(groups.values()))
    total = {
        b: {k: sum(group[b][k] for group in groups.values()) for k in stats}
        for b, stats in first.items()
    }
    fixed, full = total["16"], total["full"]
    return {
        "concepts": groups,
        "total": total,
        "passes": (
            fixed["net"] >= 4
            and 5 * fixed["net"] >= 4 * full["net"]
            and all(g["16"]["net"] >= -2 for g in groups.values())
            and 2 * fixed["checks"] <= full["checks"]
        ),
    }


def evaluate(source):
    lock = freeze(source)
    require(lock == archive.read(source / "limited-lock.json"), "different choices")
    sets = supply.sets(archive.load())
    dev = paired.load(sets["valid"], source / "anima-votes.csv")
    test = paired.load(sets["all"], source / "supply-votes.csv", readers=supply.ROLES)
    return {
        "primary": summarize(lock, anima.approved(test)),
        "development": summarize(lock, anima.approved(dev)),
        "both_new": summarize(lock, anima.approved({k: test[k] for k in ("u", "v")})),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "select":
        study.dump(args.out / "limited-lock.json", freeze(args.source))
    else:
        study.dump(args.out / "limited.json", evaluate(args.source))
