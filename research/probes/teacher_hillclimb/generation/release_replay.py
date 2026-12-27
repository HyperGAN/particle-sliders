"""Check the installed Vibe reviewer on public Anima scores. No images or live judge."""

import csv
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from particle_sliders_vibe.teacher_review import Pair, review_pairs

from research.probes.teacher_hillclimb import archive, paired
from research.probes.teacher_hillclimb.archive import require
from research.probes.teacher_hillclimb.generation import anima, inspect_pairs
from research.probes.teacher_hillclimb.generation.simulate import DATA
from research.probes.teacher_hillclimb.transfer import key


def replay(vibe, rows, reader, grades, lock):
    # Public scene and option numbers start at one. No votes in any payload.
    pairs = [
        Pair(
            r["scene"] - 1,
            r["option"] - 1,
            str(r["scene"]),
            r["boss"],
            bool(r["kept"]),
            {},
        )
        for r in rows
    ]
    calls = []

    def identity(pair):
        return vibe, pair.row + 1, pair.option + 1

    def judge(pair, state, questions):
        calls.append(identity(pair))
        return float(grades[calls[-1]]["useful"])

    with TemporaryDirectory() as folder:
        root = Path(folder)
        result = review_pairs(root, vibe=vibe, pairs=pairs, judge=judge)
        again = review_pairs(root, vibe=vibe, pairs=pairs, judge=None)
        require(again == result, "resume changed selected teachers")
        saved = archive.read(root / "teacher-review.json")

    label = f"{reader}/{vibe}"
    actual = [identity(p) for p in result]
    expected, trace = inspect_pairs.inspect(rows, lambda k: grades[k]["useful"])
    require(actual == expected, f"{label} changed slot order or selection")
    require(tuple(calls) == trace, f"{label} changed query order or count")
    readings = [
        {"pair": [k[1] - 1, k[2] - 1], "useful": float(grades[k]["useful"])}
        for k in trace
    ]
    require(saved["readings"] == readings, f"{label} wrong review receipt")
    require(
        saved["selected"] == [list(p.key) for p in result], f"{label} wrong saved slots"
    )
    original = {key(r) for r in rows if r["kept"]}
    chosen, before = anima.supported(rows, grades)
    require(set(actual) == chosen, f"{label} disagrees with exhaustive protection")
    require(
        len(actual) == len({p.scene for p in result}) == 16, f"{label} duplicate scene"
    )
    counts = (len(rows), before, len(calls), len(chosen - original))
    fields = ("available", "incumbent_first", "challenger_first", "swaps")
    require(counts == tuple(lock[f] for f in fields), f"{label} changed locked counts")
    return set(actual), before, len(calls)


def same_scene(rows, grades, floor):
    """Check how much opportunity remains if replacement must keep a scene."""
    admitted = {key(r)[:2] for r in rows if r["kept"] and r["boss"] >= floor}
    queries = []
    choices = set()
    available = 0
    for vibe, group in anima.pools(rows):
        pool = [r for r in group if key(r)[:2] in admitted and r["boss"] >= floor]
        available += len(pool)
        siblings = {r["scene"] for r in pool if not r["kept"]}
        pairs = [
            Pair(
                r["scene"] - 1,
                r["option"] - 1,
                str(r["scene"]),
                r["boss"],
                bool(r["kept"]),
                {},
            )
            for r in pool
            if r["scene"] in siblings
        ]
        choices.update(key(r) for r in pool if r["kept"] and r["scene"] not in siblings)
        if not pairs:
            continue

        def judge(pair, state, questions, name=vibe):
            queries.append((name, pair.row + 1, pair.option + 1))
            return float(grades[queries[-1]]["useful"])

        with TemporaryDirectory() as folder:
            result = review_pairs(folder, vibe=vibe, pairs=pairs, judge=judge)
        choices.update((vibe, p.row + 1, p.option + 1) for p in result)
    require(
        len(choices) == len(admitted) and {k[:2] for k in choices} == admitted,
        "same-scene review changed a scene",
    )
    return choices, len(queries), available


def main():
    print("particle-sliders-vibe", version("particle-sliders-vibe"))
    rows = archive.load()
    valid = [r for r in rows if r["valid"]]
    keys = {key(r) for r in valid}
    require((len(rows), len(keys)) == (702, 236), "different archived pool")
    dev = archive.read(DATA / "checks-dev.json")
    test = archive.read(DATA / "checks-test.json")
    require(tuple(dev["lock"]) == inspect_pairs.LOCK == (3, 14), "schedule changed")
    runs = paired.load(keys, DATA / "anima-selector.csv", readers=("s",))
    first = paired.load(keys, DATA / "anima-votes.csv", readers=("d", "e", "f"))
    second = paired.load(
        {key(r) for r in rows}, DATA / "supply-votes.csv", readers=("u", "v", "w")
    )
    selected = set()
    reviews = slots = queries = 0
    for reader, grades in {**runs, **first, **second}.items():
        lock = (test if reader in second else dev)["readers"][reader]["concepts"]
        before = after = 0
        for vibe, pool in anima.pools(valid):
            chosen, old, new = replay(vibe, pool, reader, grades, lock[vibe])
            reviews += 1
            slots += len(chosen)
            queries += new
            if reader == "s":
                selected.update(chosen)
            before += old
            after += new
        print(
            f"Reader {reader} · {before} incumbent-first checks · {after} release checks"
        )

    print(f"{reviews} reviews · {slots} ordered slots · {queries} recorded queries")
    original = {key(r) for r in rows if r["kept"]}
    with (DATA / "anima-choices.csv").open() as file:
        frozen = list(csv.DictReader(file))
    for arm, actual in (("historical", original), ("paired", selected)):
        require(
            actual == {key(r) for r in frozen if r["arm"] == arm},
            f"{arm} choices changed",
        )

    # Only the selector's choices are evaluated. Require two complete votes per pair.
    added = {k[:2] for k in selected} - {k[:2] for k in original}
    print(
        f"{len(original)} teachers · {len(selected - original)} replacements · {len(added)} new scenes"
    )
    for name, panel in (("d/e/f", first), ("u/v/w", second)):
        good = {
            k for k in keys if sum(votes[k]["useful"] for votes in panel.values()) >= 2
        }
        gained, lost = (selected - original) & good, (original - selected) & good
        print(
            f"{name} · {len(original & good)} → {len(selected & good)} useful · "
            f"{len(gained)} gained · {len(lost)} lost"
        )
        for vibe, _ in anima.pools(valid):
            local = {k for k in good if k[0] == vibe}
            print(f"  {vibe} · {len(original & local)} → {len(selected & local)}")
        for floor in (0, 0.75):
            same, count, available = same_scene(valid, runs["s"], floor)
            baseline = {k for k in original if k[:2] in {s[:2] for s in same}}
            print(
                f"  Fixed scenes, minimum ON {floor} · {len(same)} kept from {available}"
                f" · {count} checks · {len(same - original)} replacements · "
                f"{len(baseline & good)} → {len(same & good)} useful"
            )


if __name__ == "__main__":
    main()
