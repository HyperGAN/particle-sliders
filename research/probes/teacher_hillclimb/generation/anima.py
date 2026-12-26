"""Selection headroom on all admissible Anima pairs, with separate held-out readings."""

import argparse
import csv
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from .. import archive, paired, policy, study, transfer
from .. import replace as repair
from ..archive import require
from . import agreement, economize, menu, prints, replay, saving, votes
from . import simulate as s

ALL = (
    "historical",
    "individual",
    "paired",
    "review",
    "scores",
    "ablation",
    "agreement",
)
ROLE = "s"
FIELDS = ("vibe", "arm", "scene", "option")


def sources(root):
    """Find the same verified artifacts as the earlier single-image comparison."""
    require(archive.rebuild(root) == archive.TABLE.read_bytes(), "different archive")
    pins = {pin: vibe for vibe, pin in archive.source_hashes().items()}
    for p in root.glob("*/*/prepared.json"):
        identity = json.dumps(
            archive.read(p), sort_keys=True, separators=(",", ":")
        ).encode()
        pin = archive.digest(identity)
        if pin in pins:
            yield (
                pins[pin],
                p.parent,
                archive.read(p.with_name("teachers.json"))["record"],
            )


def extract(root, out):
    """Sum over all spatial positions before any export."""
    rows = archive.load()
    valid = {transfer.key(r) for r in rows if r["valid"]}
    data = {}
    for vibe, folder, records in sources(root):

        def load(record, folder=folder):
            path = folder / "images" / Path(record["path"]).parent.name / "image.png"
            raw = path.read_bytes()
            require(archive.digest(raw) == record["sha256"], "changed image")
            with Image.open(path) as image:
                require(image.size == (512, 512), "different grid")
                return prints.area(np.asarray(image.convert("RGB"), dtype=float) / 255)

        stats = {}
        for i, item in enumerate(records, 1):
            if not item["options"]:
                continue
            x = prints.features(load(item["neutral"]))
            cross = {}
            for j, option in enumerate(item["options"], 1):
                if (vibe, i, j) in valid:
                    cross[str(j)] = (x.T @ (load(option["image"]) - x[:, :3])).tolist()
            stats[str(i)] = {"gram": (x.T @ x).tolist(), "cross": cross}
        data[vibe] = stats
    study.dump(out / "anima-products.json", data)


def pools(rows):
    for v in sorted({r["vibe"] for r in rows}):
        yield v, [r for r in rows if r["vibe"] == v]


def supported(rows, labels):
    """The score of an original teacher breaks ties only after usefulness."""
    original = [transfer.key(r) for r in rows if r["kept"]]
    candidates = [
        (transfer.key(r), r["scene"], labels[transfer.key(r)]["useful"], r["boss"])
        for r in rows
    ]
    expected = set(repair.protect(candidates, original))
    order = sorted(rows, key=lambda r: (r["kept"], r["boss"]), reverse=True)
    kept = {}
    inspected = 0
    for r in order:
        if len(kept) == policy.COUNT:
            break
        if r["scene"] in kept:
            continue
        inspected += 1
        item = transfer.key(r)
        if labels[item]["useful"]:
            kept[r["scene"]] = item
    for r in order:
        if len(kept) == policy.COUNT:
            break
        if r["kept"]:
            kept.setdefault(r["scene"], transfer.key(r))
    require(
        len(kept) == policy.COUNT and set(kept.values()) == expected,
        "pair short circuit mismatch",
    )
    return expected, inspected


def table(rows, grades, stats, rule):
    """Pack each existing triple into the first three columns. Never query padding."""
    p, review = transfer.pool_for(rows, "valid", grades)

    def pad(values):
        return np.pad(values, ((0, 0), (0, 3)))

    m = menu.Menu(
        p.frame, p.off, *[pad(v) for v in (p.on, p.quality, p.matched, p.valid, review)]
    )
    start = [r["scene"] for r in rows[::3]]
    gram = np.array([stats[str(i)]["gram"] for i in start])
    cross = np.zeros((len(start), 3, 4, 3))
    for i, j in zip(*np.nonzero(p.valid), strict=True):
        cross[i, j] = stats[str(start[i])]["cross"][str(j + 1)]

    def observed(mask):
        require(not mask[:, 3:].any(), "invalid archive action")
        return agreement.paid(m, mask, gram, cross[(mask & m.valid)[:, :3]], rule)

    def keys(ids):
        return {transfer.key(rows[int(i // 6) * 3 + int(i % 6)]) for i in ids}

    return m, observed, keys


def complete(rows, grades, stats, labels):
    valid = [r for r in rows if r["valid"]]
    rule = study.locked()[1]
    m, observe, keys = table(rows, grades, stats, rule)
    paid = np.zeros_like(m.valid)
    paid[:, :3] = True
    options = observe(paid)
    scores, full = agreement.ranks()
    reviewed = keys(options.pick(agreement.Rank()))
    previous, checks = transfer.pool_for(rows, "valid", grades)
    require(
        reviewed
        == {transfer.key(rows[i]) for i in policy.choose(previous, rule, checks)},
        "different reviewed rank",
    )
    chosen, cost = supported(valid, labels)
    groups = {
        "historical": {transfer.key(r) for r in rows if r["kept"]},
        "individual": repair.repair(valid, grades),
        "paired": chosen,
        "review": reviewed,
        "scores": keys(options.pick(scores)),
        "ablation": keys(options.pick(replace(full, direction=0.0))),
        "agreement": keys(options.pick(full)),
    }
    require(
        tuple(groups) == ALL
        and all(
            len(group) == len({k[1] for k in group}) == policy.COUNT
            for group in groups.values()
        ),
        "short or duplicate historical comparison",
    )
    return groups, cost


def within_budget(rows, grades, stats, frames, good=None):
    """Force the same actual first 32 accepted starts in every comparison."""
    size = 32
    subset = rows[: size * 3]
    starts = np.array([r["scene"] for r in subset[::3]])
    require(
        len(set(starts)) == size and np.all(np.diff(starts) > 0), "wrong accepted order"
    )
    m, observe, keys = table(subset, grades, stats, study.locked()[1])
    rank = agreement.ranks()[1]
    rules = economize.plans()
    history = {a: [] for a in ("full", *rules)}
    digest = hashlib.sha256()
    for seed in range(replay.REPEATS):
        order = (
            np.random.default_rng(seed)
            .random((len(frames), 3))
            .argsort(axis=1)[starts - 1]
        )
        paid = saving.buy(m, order, None)
        choices = {
            "full": (observe(paid).pick(rank), paid),
            **economize.choices(m, seed, rank, rules, observe, order=order),
        }
        for arm, (ids, mask) in choices.items():
            selected = keys(ids)
            digest.update(mask.tobytes())
            digest.update(ids.astype("<i4").tobytes())
            require(
                len(ids) == len(choices["full"][0]) == len(selected),
                "changed archive fill",
            )
            history[arm].append(
                [
                    int(starts[-1] + mask.sum()),
                    len(ids),
                    len(selected & good) if good is not None else 0,
                ]
            )
    record = {
        "sha256": digest.hexdigest(),
        "starts": int(starts[-1]),
        "eligible_scenes": int(m.valid.any(1).sum()),
    }
    useful = {}
    for a, items in history.items():
        costs, counts, hits = np.array(items).T
        record[a] = {
            "mean_spent": float(costs.mean()),
            "mean_teachers": float(counts.mean()),
            "filled": int((counts == policy.COUNT).sum()),
        }
        useful[a] = float(hits.mean())
    return record, useful


def select(source, *, good=None):
    rows = archive.load()
    grades = transfer.ratings("a", rows)
    required = {transfer.key(r) for r in rows if r["valid"]}
    labels = paired.load(required, source / "anima-selector.csv", readers=(ROLE,))[ROLE]
    book = archive.read(source / "anima-products.json")
    frames = archive.read(study.DATA / "frames.json")
    groups = {a: set() for a in ALL}
    result = {}
    partial = {}
    for v, items in pools(rows):
        local, n = complete(items, grades, book[v], labels)
        record, partial[v] = within_budget(items, grades, book[v], frames[v], good=good)
        result[v] = {"pair_checks": n, "orders": replay.REPEATS, "prefix": record}
        for arm, choices in local.items():
            groups[arm].update(choices)
    return groups, result, partial


def chosen_rows(groups):
    return [[v, arm, str(i), str(j)] for arm in ALL for v, i, j in sorted(groups[arm])]


def freeze(out, source):
    groups, result, _ = select(source)
    with (out / "anima-choices.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(chosen_rows(groups))
    study.dump(out / "anima-lock.json", result)


def approved(labels, field="useful", minimum=2):
    return {
        item
        for item in next(iter(labels.values()))
        if sum(t[item][field] for t in labels.values()) >= minimum
    }


def account(groups, held, clear, universe):
    """Count complete votes. Do not build a passing vote from different readers."""
    useful = approved(held)
    original = groups["historical"]
    majority = {k: approved(held, k) for k in ("effect", "match", "intact")}
    preserved = {
        item
        for item in universe
        if sum(t[item]["match"] and t[item]["intact"] for t in held.values()) >= 2
    }
    unanimous = approved(held, minimum=3)
    split = approved(held, minimum=1) - unanimous

    def audit(keys):
        added, removed = keys - original, original - keys
        return {
            "selected": len(keys),
            "useful": len(keys & useful),
            "swaps": len(added),
            "gained": len(added & useful),
            "lost": len(removed & useful),
            "individual": {
                name: sum(t[i]["useful"] for i in keys) for name, t in held.items()
            },
            "split": len(keys & split),
            "unanimous": len(keys & unanimous),
            "unknowns": sum(t[i]["unknown"] for i in keys for t in held.values()),
            **{k: len(keys & selected) for k, selected in majority.items()},
            "preserved": len(keys & preserved),
            "clear_both": len(keys & clear),
        }

    by_concept = {}
    for v, scene, _ in sorted(universe & useful):
        by_concept.setdefault(v, set()).add(scene)
    return {
        "eligible": len(universe),
        "usable_options": len(universe & useful),
        "ceiling": sum(
            min(policy.COUNT, len(scenes)) for scenes in by_concept.values()
        ),
        "split": len(split & universe),
        "unknowns": sum(t[k]["unknown"] for k in universe for t in held.values()),
        "arms": {arm: audit(items) for arm, items in groups.items()},
    }


def rotations(labels, rows, original):
    audits = {}
    for selector, votes_ in labels.items():
        others = {name: table for name, table in labels.items() if name != selector}
        good = approved(others)
        reports = {}
        for v, items in pools(rows):
            base = {k for k in original if k[0] == v}
            choices, n = supported([r for r in items if r["valid"]], votes_)
            reports[v] = {
                "historical": len(base & good),
                "paired": len(choices & good),
                "swaps": len(choices - base),
                "gained": len((choices - base) & good),
                "lost": len((base - choices) & good),
                "checks": n,
            }
        audits[selector] = {
            "concepts": reports,
            "total": {
                k: sum(r[k] for r in reports.values())
                for k in next(iter(reports.values()))
            },
        }
    return audits


def evaluate(source):
    rows = archive.load()
    items = {transfer.key(r) for r in rows if r["valid"]}
    held = paired.load(items, source / "anima-votes.csv")
    groups, result, partial = select(source, good=approved(held))
    require(result == archive.read(source / "anima-lock.json"), "changed purchases")
    require(
        chosen_rows(groups)
        == list(votes.records(source / "anima-choices.csv", FIELDS)),
        "changed selections",
    )
    original, revised = paired.arms()
    require(
        groups["historical"] == original and groups["individual"] == revised,
        "earlier choices differ",
    )
    b, c = [transfer.ratings(role, rows) for role in "bc"]
    clear = {k for k in items if transfer.clear(b, k) and transfer.clear(c, k)}
    overall = account(groups, held, clear, items)
    concepts = {}
    for v in result:
        local = {k for k in items if k[0] == v}
        concepts[v] = account(
            {a: choices & local for a, choices in groups.items()}, held, clear, local
        )
    labels = paired.load(items, source / "anima-selector.csv", readers=(ROLE,))
    audit = rotations({**labels, **held}, rows, original)

    def change(t):
        a = t["arms"]
        return a["paired"]["useful"] - a["historical"]["useful"]

    delta = change(overall)
    local_change = {k: change(v) for k, v in concepts.items()}
    return {
        "overall": overall,
        "concepts": concepts,
        "orders": replay.REPEATS,
        "prefix_mean_useful": partial,
        "rotations": audit,
        "paired_screen": {
            "delta": delta,
            "by_concept": local_change,
            "passes": delta >= 5 and min(local_change.values()) >= -2,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("extract", "select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--source", type=Path, default=s.DATA)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phase == "extract":
        if args.inputs is None:
            parser.error("need --inputs to verify the original archive")
        extract(args.inputs, args.out)
    elif args.phase == "select":
        freeze(args.out, args.source)
    else:
        study.dump(args.out / "anima.json", evaluate(args.source))
