"""Define print standards and fix a training budget on development scenes alone."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, pixels, study
from ..archive import require
from . import color, palette, render, simulate

CONFIGS = (
    {"steps": 128, "lr": 0.00625},
    {"steps": 192, "lr": 0.005},
    {"steps": 256, "lr": 0.003125},
)
REPLICATES = 3


def build_reference(rows, dev):
    expected = [
        (r["scene"], r["effect"], r["action"])
        for r in dev
        if r["on_grade"] == 2 and r["effect"] != "silver"
    ]
    require(
        [(r["scene"], r["effect"], r["action"]) for r in rows] == expected,
        "different reference images",
    )
    return {"samples": rows, "standards": color.references(rows)}


def standards(source):
    record = archive.read(source / "color-reference.json")
    dev = palette.read(source / "print-dev.csv")
    require(record == build_reference(record["samples"], dev), "changed standards")
    return color.goals(record["standards"])


def reference(cache, out, source):
    dev = palette.read(source / "print-dev.csv")
    jobs = render.requests("dev", ("off", *palette.PRINTS))
    require(
        render.verify_cache(cache, jobs)
        == archive.read(source / "print-dev-source.json"),
        "different development renders",
    )
    record = build_reference(color.reference_rows(cache, dev), dev)
    study.dump(out / "color-reference.json", record)


def observe(cache, fold, goals, exports):
    """One pass over full-resolution neutral scenes. No learned score here."""
    require(fold in ("cal", "test", "heldout", "subjects"), "expected a neutral fold")
    manifest = render.verify_cache(cache, render.requests(fold, ("off",)))
    images = ((i, render.load(cache, i)) for i in render.FOLDS[fold])
    return measure_rows(images, manifest, goals, exports)


def measure_rows(images, manifest, goals, exports):
    """Measure displayed RGB changes in the supplied order, retaining no images."""
    rows = []
    values = {k: [] for k in exports}
    for i, x in images:
        base = color.codes(x)
        targets = {
            e: color.codes(color.edit(x, goal)) - base for e, goal in goals.items()
        }
        row = {
            "scene": i,
            "gram": color.full_gram(x).tolist(),
            "energy": {e: color.dots(y, y) for e, y in targets.items()},
        }
        rows.append(row)
        for k, (e, w) in exports.items():
            values[k].append(list(color.moments(x, base, targets[e], w)))
    return {"source": manifest, "rows": rows}, values


def bank(panel, fold):
    return matrices(panel, render.FOLDS[fold])


def matrices(panel, order):
    rows = panel["rows"]
    require(
        [r["scene"] for r in rows] == list(order),
        "missing or unordered evaluation images",
    )
    gram = np.array([r["gram"] for r in rows])
    require(
        gram.shape == (len(rows), 4, 4)
        and np.isfinite(gram).all()
        and np.allclose(gram, gram.transpose(0, 2, 1))
        and (gram[:, -1, -1] == 512**2).all()
        and np.linalg.eigvalsh(gram).min() >= -1e-6,
        "invalid RGB statistics",
    )
    return gram


def visible(panel, effect, values):
    """Summarize all displayed scenes. A weak reference still consumes a slot."""
    require(len(values) == len(panel["rows"]), "missing displayed measurement")
    energy = [row["energy"][effect] for row in panel["rows"]]
    g, s = np.asarray(values).T
    passed, gain, spill, strong = color.displayed(energy, g, s)
    return {
        **color.summary(passed),
        "weak": int((~strong).sum()),
        "excess": int((strong & (spill > pixels.SPILL_LIMIT)).sum()),
        "dose_low": int((strong & (gain < 1 - pixels.GAIN_TOLERANCE)).sum()),
        "dose_high": int((strong & (gain > 1 + pixels.GAIN_TOLERANCE)).sum()),
    }


def wrong(gram, goals, effect, w):
    return [
        e
        for e, goal in goals.items()
        if e != effect
        and color.summary(pixels.passing(*pixels.readings(gram, w, goal)))["working"]
    ]


def tasks():
    for i, e in enumerate(palette.PRINTS):
        for j in range(REPLICATES):
            yield e, 719000 + 10 * i + j


def budget(rows, cal, goals):
    gram = bank(cal, "cal")
    trace = []
    require(0 < len(rows) <= len(CONFIGS), "invalid pilot length")
    for idx, trial in enumerate(rows):
        require(
            not trace or not trace[-1]["qualified"],
            "pilot continued past qualification",
        )
        require(
            trial["config"] == CONFIGS[idx]
            and [(r["effect"], r["seed"]) for r in trial["fits"]] == list(tasks()),
            "different pilot",
        )
        total = other = 0
        counts = {}
        for r in trial["fits"]:
            e = r["effect"]
            w = np.array(r["weight"])
            require(
                w.shape == (4, 3) and np.isfinite(w).all(), "invalid calibration fit"
            )
            measured = visible(cal, e, r["display"])
            errors = wrong(gram, goals, e, w)
            total += measured["working"]
            other += len(errors)
            counts[str(r["seed"])] = {**measured, "wrong": errors}
        trace.append(
            {
                "config": CONFIGS[idx],
                "qualified": total == len(counts) and not other,
                "correct": total,
                "wrong": other,
                "counts": counts,
            }
        )
    best = max(trace, key=lambda r: (r["correct"], -r["wrong"]))
    return {"trace": trace, "config": best["config"], "qualified": best["qualified"]}


def pilot(cache, out, source):
    from ..field import fit

    goals = standards(source)
    dev_jobs = list(render.requests("dev", ("off", *palette.PRINTS)))
    require(
        render.verify_cache(cache, dev_jobs)
        == archive.read(source / "print-dev-source.json"),
        "different development inputs",
    )
    x = color.inputs(color.area_fields(cache, render.requests("dev", ("off",))))
    rows = []
    for config in CONFIGS:
        exports = {
            (e, k): (e, fit(x, x @ goals[e], seed=k, width=4, **config))
            for e, k in tasks()
        }
        cal, dots = observe(cache, "cal", goals, exports)
        rows.append(
            {
                "config": config,
                "fits": [
                    {
                        "effect": e,
                        "seed": k,
                        "weight": exports[e, k][1].tolist(),
                        "display": dots[e, k],
                    }
                    for e, k in tasks()
                ],
            }
        )
        summary = budget(rows, cal, goals)
        print(
            config,
            summary["trace"][-1]["correct"],
            summary["trace"][-1]["wrong"],
            flush=True,
        )
        study.dump(out / "color-cal.json", cal)
        study.dump(out / "color-pilot.json", rows)
        study.dump(out / "color-lock.json", summary)
        if summary["qualified"]:
            break


def locked(source):
    goals = standards(source)
    past = archive.read(source / "color-pilot.json")
    report = budget(past, archive.read(source / "color-cal.json"), goals)
    require(
        (report["qualified"] or len(past) == len(CONFIGS))
        and report == archive.read(source / "color-lock.json"),
        "incomplete or changed pilot",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference", "pilot", "check"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, default=simulate.DATA)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "check":
        study.dump(args.out / "color-lock.json", locked(args.source))
    elif args.cache is None:
        parser.error("provide --cache")
    elif args.stage == "reference":
        reference(args.cache, args.out, args.source)
    else:
        pilot(args.cache, args.out, args.source)
