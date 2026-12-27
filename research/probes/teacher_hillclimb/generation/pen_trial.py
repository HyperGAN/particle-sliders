"""Lock native-resolution ink lessons and their cheap ridge alternatives."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import archive, field_control, study
from ..archive import require
from . import lines, release, simulate

DEV = "development"
TEST = "test"
FILE = {DEV: "pen-dev", TEST: "pen-test"}
FROZEN = {
    DEV: "70362b4f139c9815519df1693aaa1540de460f634aea644091ee78b8849c0629",
    TEST: "2adc0189fe0c2ee6b739171c15a46e09d55674f6406d182dcc399cb9e0901820",
}
WEIGHTS = "pen-weights.json"
WEIGHT_HASH = "27dfdc9ff9b5fd254c3a3a620432d015ce8e22218f80fa340b65f388ccb92f40"


def policies(stage, source):
    """Each entry is a label, a feature family, an input and a color rule."""
    if stage == DEV:
        for name in lines.CANDIDATES:
            tip, curve = name.split("/")
            yield name, tip, "wide", curve
        for tip in lines.TIPS:
            yield tip + "/prior", tip, "prior", ""
            yield tip + "/paired", tip, "paired", ""
            yield tip + "/neutral", tip, "neutral", "strokes"
        yield "tone", "tone", "wide", "median"
    else:
        from . import pen_review

        selected = pen_review.locked(source)
        tip, curve = selected["teacher"].split("/")
        pen = selected["prior"].split("/")[0]
        for arm in ("wide", "balanced", "first", "neutral"):
            yield arm, tip, arm, curve
        yield "paired", tip, "paired", ""
        yield "prior", pen, "prior", ""
        yield "tone", "tone", "wide", curve


def goal(source_data, arm, curve):
    if arm == "paired":
        return None
    if arm == "prior":
        return lines.weight(lines.PRIOR)
    v = source_data[arm]
    colors = lines.curve(v, curve)
    require(
        np.array_equal(colors, lines.curve(np.roll(v, 1, axis=0), curve)),
        "change from shifting the positives",
    )
    return lines.weight(colors)


def data(cache, stage, source):
    features, raw, profiles = lines.read(cache, source, stage)
    rows = {}
    for name, tip, arm, curve in policies(stage, source):
        x = features[tip]
        w = goal(profiles, arm, curve)
        y = raw if w is None else x @ w
        rows[name] = (x, y)
    return features, raw, profiles, rows


def plan(inputs, stage, source):
    features, raw, profiles, rows = inputs
    grams = {}
    for tip, x in features.items():
        g, h = lines.observations(x, raw)
        grams[tip] = {"gram": g.tolist(), "paired": h.tolist()}
    return {
        "stage": stage,
        "seed": lines.BASE_SEED + (stage == TEST),
        "release": release.VERSION,
        "purchases": {
            k: [list(v) for v in ids]
            for k, ids in lines.choices(source, lines.BLOCKS[stage]).items()
            if k in profiles
        },
        "curves": {a: v.tolist() for a, v in profiles.items()},
        "products": grams,
        "lessons": {a: lines.lesson(x, y)[2] for a, (x, y) in rows.items()},
    }


def baseline(record, stage, source):
    """From stored moments recover each cheap projection without the images."""
    profiles = {a: np.asarray(v) for a, v in record["curves"].items()}
    result = {}
    for name, tip, arm, curve in policies(stage, source):
        moments = record["products"][tip]
        g = np.asarray(moments["gram"])
        w = goal(profiles, arm, curve)
        h = np.asarray(moments["paired"]) if w is None else g @ w
        result[name] = {"tip": tip, "w": lines.ridge(g, h).tolist()}
    return result


def locked(source, stage):
    file = source / (FILE[stage] + "-plan.json")
    require(archive.digest(file.read_bytes()) == FROZEN[stage], "changed ink plan")
    item = archive.read(file)
    require(
        item["stage"] == stage
        and item["release"] == release.VERSION
        and item["seed"] == lines.BASE_SEED + (stage == TEST)
        and set(item["lessons"]) == {k[0] for k in policies(stage, source)}
        and all(
            r["config"] == field_control.locked() for r in item["lessons"].values()
        ),
        "different ink lesson",
    )
    return item


def first_fit(train, a, b, seed, config):
    """Never retry a failed attempt or silently substitute another method."""
    try:
        w = train(a, b, seed=seed, release=release.VERSION, **config)
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        import traceback

        traceback.print_exc()
        return None, type(exc).__name__
    if not isinstance(w, np.ndarray) or w.shape != (13, 3) or not np.isfinite(w).all():
        return None, "invalid export"
    return w.tolist(), None


def fit(out, source, cache):
    from ..field import fit as train

    require(all(version(k) == v for k, v in release.STACK.items()), "wrong release")
    record = locked(source, TEST)
    inputs = data(cache, TEST, source)
    require(plan(inputs, TEST, source) == record, "different pixels or targets")
    fits = {}
    failed = {}
    for name, (x, y) in inputs[-1].items():
        a, b, receipt = lines.lesson(x, y)
        require(receipt == record["lessons"][name], "different input tensors")
        fits[name], error = first_fit(train, a, b, record["seed"], receipt["config"])
        if error is not None:
            failed[name] = error
    study.dump(
        out / WEIGHTS, {"source": FROZEN[TEST], "weights": fits, "failed": failed}
    )


def exports(source):
    path = source / WEIGHTS
    require(archive.digest(path.read_bytes()) == WEIGHT_HASH, "changed ink weights")
    record = archive.read(path)
    fits = record["weights"]
    require(
        record["source"] == FROZEN[TEST]
        and set(record["failed"]) == {k for k, v in fits.items() if v is None}
        and all(
            np.shape(w) == (13, 3) and np.isfinite(w).all()
            for w in fits.values()
            if w is not None
        ),
        "incorrect ink export",
    )
    return record


def methods(source, stage):
    record = locked(source, stage)
    fast = baseline(record, stage, source)
    require(
        fast == archive.read(source / (FILE[stage] + "-ridge.json")),
        "changed prediction",
    )
    if stage == DEV:
        versions = {a: (v["tip"], np.asarray(v["w"])) for a, v in fast.items()}
    else:
        trained = exports(source)
        require(set(trained["weights"]) == set(fast), "missing fit")
        versions = {
            a: (v["tip"], np.asarray(trained["weights"][a]))
            for a, v in fast.items()
            if a not in trained["failed"]
        }
        for name in ("wide", "paired"):
            versions[name + "-ridge"] = fast[name]["tip"], np.asarray(fast[name]["w"])
        versions["authored"] = fast["prior"]["tip"], lines.weight(lines.PRIOR)
    versions.update(mono=("tone", lines.MONO), off=("tone", lines.IDENTITY))
    return versions


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("plan", "ridge", "fit"))
    p.add_argument("stage", choices=FILE)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    name = FILE[args.stage]
    if args.mode == "ridge":
        record = locked(args.source, args.stage)
        study.dump(
            args.out / (name + "-ridge.json"), baseline(record, args.stage, args.source)
        )
    elif not args.cache:
        p.error("need --cache")
    elif args.mode == "plan":
        inputs = data(args.cache, args.stage, args.source)
        study.dump(
            args.out / (name + "-plan.json"), plan(inputs, args.stage, args.source)
        )
    elif args.stage == TEST:
        fit(args.out, args.source, args.cache)
    else:
        p.error("no development game fits")
