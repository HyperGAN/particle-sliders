"""Use fewer paired inspections to implement the same protected replacement."""

import argparse
from itertools import product
from math import isfinite
from numbers import Integral, Real
from pathlib import Path

from .. import archive, paired, policy, study, transfer
from .. import replace as repair
from ..archive import require
from . import anima, supply
from .simulate import DATA

GRID = tuple(product((1, 2, 3, 10), (0, 4, 6, 8, 10, 12, 14, 16)))
LOCK = (3, 14)


def order(rows):
    """One concept with hard-gated options in their stored order."""

    def valid(r):
        # Internal print replays append two tie breakers to the ON score.
        priority = r["boss"] if isinstance(r["boss"], tuple) else (r["boss"],)
        return (
            all(
                isinstance(r[k], Integral) and r[k] in (0, 1) for k in ("valid", "kept")
            )
            and r["valid"] == 1
            and all(
                isinstance(r[k], Integral) and not isinstance(r[k], bool)
                for k in ("scene", "option")
            )
            and priority
            and all(isinstance(v, Real) and isfinite(v) for v in priority)
        )

    require(
        all(valid(r) for r in rows)
        and len({r["vibe"] for r in rows}) == 1
        and len({isinstance(r["boss"], tuple) for r in rows}) == 1,
        "need a single valid pool",
    )
    original = [transfer.key(r) for r in rows if r["kept"]]
    priority = [
        transfer.key(r)
        for r in sorted(rows, key=lambda r: (r["kept"], r["boss"]), reverse=True)
    ]
    require(
        len(set(priority)) == len(rows)
        and len(original) == len({k[1] for k in original}) == policy.COUNT,
        "incomplete or duplicate pool",
    )
    return original, priority


def inspect(rows, read, *, schedule=LOCK):
    """read(key) returns one useful vote. Do not pass unseen grades in rows."""
    original, priority = order(rows)
    incumbents = priority[: policy.COUNT]
    others = priority[policy.COUNT :]
    active = {k[1]: k for k in incumbents}
    grades = {}

    def check(k):
        if k not in grades:
            answer = read(k)
            require(isinstance(answer, bool), "require one usefulness bit")
            grades[k] = answer
        return grades[k]

    def weakest():
        for k in reversed(incumbents):
            if active.get(k[1]) == k and not check(k):
                return k
        return None

    early, finish = schedule
    for j, item in enumerate(others):
        scene = item[1]
        protected = sum(grades.get(k, False) for k in active.values())
        if protected == policy.COUNT:
            break
        current = active.get(scene)
        if grades.get(current, False):
            continue
        if current is not None:
            count = sum(i[1] == scene for i in others[j:])
            if count >= early and check(current):
                continue
        if protected >= finish:
            if weakest() is None:
                break
            if grades.get(current, False):
                continue
        if not check(item):
            continue
        if current is not None:
            if not check(current):
                active[scene] = item
        else:
            victim = weakest()
            if victim is None:
                break
            del active[victim[1]]
            active[scene] = item

    # All selected challengers have a confirmed useful vote. Their priority
    # relative to each other is therefore known without any more queries.
    kept = set(active.values())
    new = iter(k for k in others if k in kept)
    return [k if k in kept else next(new) for k in original], tuple(grades)


def certificate(priority, selected, positive):
    """Minimum number of bits that can certify this particular result.

    priority resolves ties between binary useful votes, best first.
    If a chosen item loses the tie with a competitor, both bits are
    forced. Otherwise their comparison needs the winner's positive
    vote or the loser's negative vote. The remaining constraints are
    a bipartite vertex cover. Its size equals a maximum matching.
    """
    value = {item: -i for i, item in enumerate(priority)}
    chosen = set(selected)
    scenes = {k[1] for k in chosen}
    require(
        len(value) == len(priority)
        and chosen <= value.keys()
        and len(scenes) == len(selected),
        "duplicate or unknown choice",
    )
    mandatory = set()
    edges = []
    for x in chosen:
        for y in value.keys() - chosen:
            if y[1] in scenes and x[1] != y[1]:
                continue
            require(
                (x in positive, value[x]) > (y in positive, value[y]),
                "choice loses comparison",
            )
            if x not in positive:
                mandatory.add(y)
            elif y in positive:
                mandatory.add(x)
            elif value[x] < value[y]:
                mandatory.update((x, y))
            else:
                edges.append((x, y))

    graph = {}
    for x, y in edges:
        if x not in mandatory and y not in mandatory:
            graph.setdefault(x, []).append(y)
    paired_to = {}

    def augment(x, visited):
        for y in graph[x]:
            if y in visited:
                continue
            visited.add(y)
            if y not in paired_to or augment(paired_to[y], visited):
                paired_to[y] = x
                return True
        return False

    for x in graph:
        augment(x, set())
    return len(mandatory) + len(paired_to)


def compare(rows, grades, schedule):
    original, priority = order(rows)
    positive = {k for k in priority if grades[k]["useful"]}
    expected = repair.protect(
        [
            (transfer.key(r), r["scene"], transfer.key(r) in positive, r["boss"])
            for r in rows
        ],
        original,
    )
    old, full = anima.supported(rows, grades)
    result, queries = inspect(rows, lambda k: k in positive, schedule=schedule)
    require(result == expected and old == set(result), "replacement order changed")
    minimum = certificate(priority, result, positive)
    require(minimum <= min(full, len(queries)), "invalid query bound")
    return {
        "available": len(rows),
        "incumbent_first": full,
        "challenger_first": len(queries),
        "minimum": minimum,
        "swaps": len(set(result) - set(original)),
    }


def report(rows, tables, schedule):
    readers = {}

    def add(groups):
        return {k: sum(t[k] for t in groups) for k in groups[0]}

    for role, table in tables.items():
        concepts = {v: compare(pool, table, schedule) for v, pool in anima.pools(rows)}
        readers[role] = {"concepts": concepts, "total": add(list(concepts.values()))}
    return {"readers": readers, "total": add([t["total"] for t in readers.values()])}


def develop(source):
    valid = [r for r in archive.load() if r["valid"]]
    keys = {transfer.key(r) for r in valid}
    tables = paired.load(keys, source / "anima-selector.csv", readers=("s",))
    tables.update(paired.load(keys, source / "anima-votes.csv"))
    trace = [
        {
            "schedule": list(s),
            "cost": report(valid, tables, s)["total"]["challenger_first"],
        }
        for s in GRID
    ]
    winner = min(trace, key=lambda r: r["cost"])
    require(tuple(winner["schedule"]) == LOCK, "different review order")
    return {"lock": list(LOCK), "trace": trace, **report(valid, tables, LOCK)}


def evaluate(source):
    all_rows = archive.load()
    all_keys = {transfer.key(r) for r in all_rows}
    labels = paired.load(all_keys, source / "supply-votes.csv", readers=supply.ROLES)
    valid = [r for r in all_rows if r["valid"]]
    require(
        develop(source) == archive.read(source / "checks-dev.json"),
        "different development trace",
    )
    result = report(valid, labels, LOCK)
    counts = result["total"]
    result["qualifies"] = (
        100 * counts["challenger_first"] <= 85 * counts["incumbent_first"]
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = develop(args.source) if args.stage == "dev" else evaluate(args.source)
    study.dump(args.out / f"checks-{args.stage}.json", result)
