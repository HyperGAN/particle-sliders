"""Reproduce paid prompt choices on SD-Turbo. No held-out visual vote enters here."""

import argparse
import csv
import io
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import agreement, breadth, economize, menu, palette, render, rescue, retry
from . import simulate as s

BLOCKS = ("first", "second")
BASE = ("suffix", "prefix", "balanced", "fixed", "sham", "adaptive", "retry")
WIDE = ("wide", "scores", "ablation", "agreement")
VISUAL = ("visual", "visual_agreement")
DESCRIPTIONS = (2, 5)
STANDARD = (*BASE, *WIDE, *VISUAL)
DISCOUNTED = (*economize.ARMS, "minimum")
FALLBACKS = {"balanced_rescue": "balanced", "agreement_rescue": "agreement"}
ARMS = (*STANDARD, *DISCOUNTED, *FALLBACKS)
HEAD = ("block", "effect", "arm", "slot", "scene", "action")


def seed(block, effect):
    return 710000 + 1000 * BLOCKS.index(block) + palette.PRINTS.index(effect)


def indices(block):
    start = len(render.SCENES) + 8 * BLOCKS.index(block)
    return (*render.FOLDS[block], *range(start, start + 8))


def extra_jobs(block, effects=palette.PRINTS):
    """The locked wide rule spends exactly two attempts at each new neutral."""
    plan = breadth.locked()
    require(plan.starts == 32 and plan.start == 2, "different expansion")
    for row, i in enumerate(indices(block)[24:], 24):
        yield i, "off", 0
        for effect in effects:
            order = retry.schedule(plan.starts, seed(block, effect))
            for k in sorted(order[row, :2]):
                yield i, effect, int(k)


def extra_with_descriptions(block):
    ordered = list(extra_jobs(block))
    for i, e, k in ordered:
        yield i, e, k
        # Keep each new neutral before its positives. Never duplicate a charge.
        if e == "off":
            for name in palette.PRINTS:
                for j in DESCRIPTIONS:
                    if (i, name, j) not in ordered:
                        yield i, name, j


def jobs(block):
    return [
        *render.requests(block, ("off", *palette.PRINTS)),
        *extra_with_descriptions(block),
    ]


def area(rgb):
    """Average into a 64 × 64 training field before pixel clipping."""
    h, w, c = rgb.shape
    require(c == 3 and h % 64 == 0 and w % 64 == 0, "incompatible image")
    return (
        rgb.reshape(64, h // 64, 64, w // 64, 3)
        .mean((1, 3), dtype=np.float64)
        .reshape(-1, 3)
    )


def features(x):
    """A shared affine RGB model with one constant column."""
    return np.column_stack((x, np.ones(len(x))))


def measures(cache, block):
    """Store cross-products for wide, description and fallback schedules."""
    seen = {e: retry.schedule(32, seed(block, e)) for e in palette.PRINTS}
    book = {}
    rows = []
    for i, e, k in jobs(block):
        rgb = render.load(cache, i, e, k)
        if e == "off":
            neutral = palette.describe(palette.display(rgb))
            x = features(area(rgb))
            book[str(i)] = {"gram": (x.T @ x).tolist(), "cross": {}}
            continue
        values = palette.measure(neutral, palette.describe(palette.display(rgb)), e)
        rows.append(dict(zip(palette.HEAD, [i, e, k, *values], strict=True)))
        position = indices(block).index(i)
        # Each fallback may pay for a third attempt only on the original 24.
        count = 3 if position < 24 else 2
        if k in seen[e][position, :count] or k in DESCRIPTIONS:
            diff = area(rgb) - x[:, :3]
            book[str(i)]["cross"][f"{e}-{k}"] = (x.T @ diff).tolist()
    return rows, book


def optimize(rows):
    """The best static wording set may differ from one requested style to another."""
    rule = study.locked()[1]
    results = {}
    for e in palette.PRINTS:
        m = palette.panel(rows, render.FOLDS["dev"], e)
        value = retry.rank(m, m.off[:, None], rule)
        trials = []
        for actions in combinations(range(menu.ACTIONS), 3):
            best = value[:, actions].max(axis=1)
            valid = m.valid[:, actions]
            clear = valid & (m.review[:, actions] >= 1)
            trials.append(
                {
                    "actions": list(actions),
                    "clear": int(clear.any(1).sum()),
                    "valid": int(valid.any(1).sum()),
                    "score": round(float(best[np.isfinite(best)].sum()), 8),
                }
            )
        best = max(trials, key=lambda r: (r["clear"], r["valid"], r["score"]))
        results[e] = {"best": best, "trials": trials}
    return results


def static(block, effect, table, plan, rule):
    ids, take = menu.collect(table, plan, rule, seed(block, effect))
    paid = np.zeros_like(table.valid)
    paid[np.arange(len(table.frame))[:, None], take] = True
    return ids, paid


def wide_table(rows, block, effect):
    """Unbought extra variants have no score and can never be selected."""
    scenes = indices(block)
    local = {
        (r["scene"], r["action"]): r
        for r in rows
        if r["effect"] == effect and r["scene"] in scenes
    }
    require(
        set(local) == {(i, k) for i, e, k in jobs(block) if e == effect},
        "incorrect treatments",
    )
    packed = []
    for i in scenes:
        measured = [k for k in range(6) if (i, k) in local]
        example = local[i, measured[0]]
        for k in range(6):
            if (i, k) in local:
                packed.append(local[i, k])
            else:
                # Inert padding for the rectangular array, never used as evidence.
                packed.append(
                    dict(
                        example,
                        action=k,
                        valid=0,
                        on=0.0,
                        matched=0.0,
                        quality=0.0,
                        on_grade=-1,
                    )
                )
    return palette.panel(packed, scenes, effect), set(local)


def minimum(valid, order):
    """Pay the 32 first attempts, then stop when 16 distinct scenes qualify."""
    require(
        valid.shape == (32, menu.ACTIONS) and order.shape == valid.shape,
        "expected 32 scenes",
    )
    first, second = order[:, :2].T
    require((first != second).all(), "duplicate action")
    mask = np.zeros_like(valid)
    mask[np.arange(32), first] = True
    passed = valid[np.arange(32), first]
    count = int(passed.sum())
    for i in np.flatnonzero(~passed):
        if count >= COUNT:
            break
        mask[i, second[i]] = True
        count += int(valid[i, second[i]])
    return mask


def compare(block, effect, rows, book, locked):
    full, present = wide_table(rows, block, effect)
    table = breadth.prefix(full, 24)
    rule = study.locked()[1]
    trial = seed(block, effect)
    feedback = s.locked()
    choices = {}
    plans = (
        menu.SUFFIX,
        menu.PREFIX,
        "balanced",
        tuple(locked[effect]["best"]["actions"]),
    )
    for name, plan in zip(BASE[:4], plans, strict=True):
        choices[name] = static(block, effect, table, plan, rule)
    for name in ("sham", "adaptive"):
        ids, take = menu.collect(table, feedback, rule, trial, sham=name == "sham")
        paid = np.zeros_like(table.valid)
        paid[np.arange(len(table.frame))[:, None], take] = True
        choices[name] = ids, paid
    choices["retry"] = retry.collect(table, retry.locked(), rule, trial)
    wide, used = breadth.collect(full, breadth.locked(), rule, trial)
    choices["wide"] = wide, used
    scenes = indices(block)
    gram = np.array([book[str(i)]["gram"] for i in scenes])

    def cross(mask):
        return np.array(
            [
                book[str(scenes[r])]["cross"][f"{effect}-{k}"]
                for r, k in zip(
                    *np.nonzero(mask & full.valid[: len(mask)]), strict=True
                )
            ]
        )

    def observations(mask):
        return agreement.paid(full, mask, gram, cross(mask), rule)

    pairs = observations(used)
    require(np.array_equal(wide, pairs.pick(agreement.Rank())), "new wide baseline")
    scores, full_rank = agreement.ranks()
    for name, rank in zip(
        WIDE[1:], (scores, replace(full_rank, direction=0.0), full_rank), strict=True
    ):
        choices[name] = pairs.pick(rank), used

    visual = np.zeros_like(used)
    visual[:, DESCRIPTIONS] = True
    descriptions = observations(visual)
    choices["visual"] = descriptions.pick(agreement.Rank()), visual
    choices["visual_agreement"] = descriptions.pick(full_rank), visual

    choices.update(
        economize.choices(full, trial, full_rank, economize.plans(), observations)
    )
    order = retry.schedule(32, trial)
    small = minimum(full.valid, order)
    choices["minimum"] = observations(small).pick(full_rank), small
    for name, baseline in FALLBACKS.items():
        mask = rescue.purchase(full.valid, order, baseline)
        new = rescue.choose(full, mask, gram, cross(mask), baseline)
        old, before = choices[baseline]
        require(
            len(new) >= len(old)
            and (
                len(old) < COUNT
                or (np.array_equal(mask, before) and np.array_equal(old, new))
            ),
            "changed a complete print collection",
        )
        choices[name] = new, mask
    for name, (ids, paid) in choices.items():
        total = len(paid) + int(paid.sum())
        require(
            paid.any(axis=1).all()
            and (64 <= total <= 96 if name in DISCOUNTED else total == 96),
            "unmatched budget",
        )
        if name in DISCOUNTED:
            require(
                not (paid & ~used).any() and len(ids) == len(wide),
                "extra purchases or changed fill",
            )
        require(
            all(
                (scenes[r], k) in present
                for r, k in zip(*np.nonzero(paid), strict=True)
            ),
            "charged an unrendered cell",
        )
        require(
            len(set(ids // 6)) == len(ids) <= COUNT
            and (ids >= 0).all()
            and paid.ravel()[ids].all()
            and full.valid.ravel()[ids].all(),
            "invalid selection",
        )
    return choices


def decisions(source):
    rows = palette.read(source / "print-measures.csv")
    require(
        [(r["scene"], r["effect"], r["action"]) for r in rows]
        == [job for b in BLOCKS for job in jobs(b) if job[1] != "off"],
        "menu cells changed",
    )
    book = archive.read(source / "print-products.json")
    locked = archive.read(s.DATA / "print-lock.json")
    require(
        locked == optimize(palette.read(s.DATA / "print-dev.csv")),
        "development lock changed",
    )
    orders = {}
    with io.StringIO(newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(HEAD)
        for b in BLOCKS:
            for e in palette.PRINTS:
                for arm, (ids, paid) in compare(b, e, rows, book, locked).items():
                    orders[f"{b}/{e}/{arm}"] = [
                        np.flatnonzero(row).tolist() for row in paid
                    ]
                    for slot, j in enumerate(ids, 1):
                        writer.writerow([b, e, arm, slot, indices(b)[j // 6], j % 6])
        return file.getvalue().encode("ascii"), orders


def select(out, source):
    slots, orders = decisions(source)
    (out / "print-choices.csv").write_bytes(slots)
    study.dump(out / "print-paid.json", orders)


def verify(source):
    """Rebuild every paid menu and teacher choice before using it."""
    slots, orders = decisions(source)
    require(
        slots == (source / "print-choices.csv").read_bytes(), "different teacher order"
    )
    require(orders == archive.read(source / "print-paid.json"), "different purchases")


def extract(cache, out):
    cells = []
    book = {}
    all_jobs = []
    for b in BLOCKS:
        items, stats = measures(cache, b)
        cells.extend(items)
        book.update(stats)
        all_jobs.extend(jobs(b))
    palette.save(out / "print-measures.csv", cells)
    study.dump(out / "print-products.json", book)
    study.dump(out / "print-source.json", render.verify_cache(cache, all_jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "extra", "extract", "select"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--source", type=Path, default=s.DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "extra":
        if not args.cache or not args.model:
            parser.error("provide --model and --cache")
        render.verify_model(args.model)
        render.collect(
            args.model,
            args.cache,
            [job for b in BLOCKS for job in extra_with_descriptions(b)],
        )
    if args.stage == "dev":
        if args.cache:
            palette.save(
                args.out / "print-dev.csv",
                palette.table(args.cache, render.FOLDS["dev"]),
            )
            manifest = render.verify_cache(
                args.cache, render.requests("dev", ("off", *palette.PRINTS))
            )
            study.dump(args.out / "print-dev-source.json", manifest)
        table = palette.read(
            (args.out if args.cache else args.source) / "print-dev.csv"
        )
        study.dump(args.out / "print-lock.json", optimize(table))
    if args.stage == "extract":
        if not args.cache:
            parser.error("provide --cache")
        extract(args.cache, args.out)
    if args.stage == "select":
        select(args.out, args.source)
