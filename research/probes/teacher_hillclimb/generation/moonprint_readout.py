"""Check the 32 filters learned from archived Moonprint pairs on 64 other Anima outputs."""

import argparse
from pathlib import Path

import numpy as np

from .. import archive, study
from ..archive import require
from . import color, moonprint, output_votes, readout, simulate, standards, votes

MEASURE = "moonprint-test.json"
VOTES = "moonprint-votes.csv"
LINK = "moonprint-votes.json"
STOCK = ("exact", "direct", "palette", "mean", "mean_neutral", "shared")
INSPECT = (*STOCK, "fast_mean", "identity")
SCENES = range(64)


def links(source):
    return {
        k: archive.digest((source / k).read_bytes())
        for k in (moonprint.PLAN, moonprint.PARAMETERS, "color-reference.json")
    }


def exports(rows, goals):
    """Keep all three seeds and the cheap learner, plus four reference doses."""
    result = {str(j): ("cyan", w) for j, (*_, w) in enumerate(rows)}
    for a in readout.DOSES:
        result[f"cyan-{a}"] = ("cyan", goals["cyan"] * a)
    return result


def filters(rows):
    selected = {
        c.target: w
        for c, learner, seed, w in rows
        if learner == "stock" and seed == moonprint.SEEDS[0] and c.target in STOCK
    }
    (selected["fast_mean"],) = [
        w for c, learner, _, w in rows if learner == "fast" and c.target == "mean"
    ]
    selected["identity"] = np.zeros((4, 3))
    require(tuple(selected) == INSPECT, "wrong inspection arms")
    return selected


def pairs(x, selected, scene):
    original = color.codes(x).astype(np.uint8)
    for name, w in selected.items():
        if w.ndim == 3:
            # A balanced display panel may assign each image to one of four fits.
            require(w.shape == (64, 4, 3) and scene in SCENES, "bad display schedule")
            w = w[scene]
        yield name, (original, color.codes(color.edit(x, w)).astype(np.uint8))


def measure(out, source, root):
    plan, load = moonprint.private(root, source)
    rows = moonprint.table(source)
    images = (load(v, pos) for v, pos in plan["test"])
    record(out / MEASURE, source, rows, filters(rows), images, links(source))


def record(path, source, rows, chosen, inputs, files):
    goals = standards.standards(source)
    full = exports(rows, goals)
    digests = []

    def images():
        for i, x in enumerate(inputs):
            require(
                all(color.edit(x, w, 0.0) is x for _, w in full.values()), "OFF changed"
            )
            digests.append(
                {
                    name: output_votes.identity(*pair)
                    for name, pair in pairs(x, chosen, i)
                }
            )
            yield i, x

    manifest = {"files": files, "off_bitwise": True, "pixels": digests}
    panel, values = standards.measure_rows(images(), manifest, goals, full)
    study.dump(
        path,
        {
            "panel": panel,
            "moments": values,
            "receipt": readout.receipt(full, goals, values, panel),
        },
    )


def checked(source):
    return verify(source, moonprint.table(source), MEASURE, INSPECT, links(source))


def verify(source, rows, name, inspect, files):
    goals = standards.standards(source)
    data = archive.read(source / name)
    panel, values = data["panel"], data["moments"]
    record = panel["source"]
    full = exports(rows, goals)
    require(
        record["files"] == files
        and record["off_bitwise"] is True
        and len(record["pixels"]) == 64
        and all(set(x) == set(inspect) for x in record["pixels"])
        and values.keys() == full.keys()
        and not np.any(values["cyan-0.0"])
        and data["receipt"] == readout.receipt(full, goals, values, panel),
        "stale Moonprint measurements",
    )
    gram = standards.matrices(panel, SCENES)
    return rows, goals, panel, gram, values


def assign(panel, inspect=INSPECT):
    """Merge identical pairs only for the same neutral."""
    assignment = {}
    for i, digests in enumerate(panel["source"]["pixels"]):
        seen = {}
        for j, name in enumerate(inspect):
            digest = digests[name]
            require(
                len(digest) == 64 and len(bytes.fromhex(digest)) == 32,
                "bad displayed pair",
            )
            assignment[i, name] = (i, "cyan", seen.setdefault(digest, j))
    return assignment


def displays(source, root):
    rows, _, panel, _, _ = checked(source)
    plan, load = moonprint.private(root, source)
    inputs = (load(v, pos) for v, pos in plan["test"])
    yield from checked_pairs(inputs, panel, filters(rows))


def checked_pairs(inputs, panel, chosen):
    assignment = assign(panel, chosen)
    for i, x in zip(SCENES, inputs, strict=True):
        for j, (name, images) in enumerate(pairs(x, chosen, i)):
            require(
                output_votes.identity(*images) == panel["source"]["pixels"][i][name],
                "different Moonprint display",
            )
            key = assignment[i, name]
            if key[2] == j:
                yield key, images


def receipt(source, out):
    return {
        "measurements": archive.digest((source / MEASURE).read_bytes()),
        "votes": archive.digest((out / VOTES).read_bytes()),
    }


def seal(source, out):
    study.dump(out / LINK, receipt(source, out))


def visual(source, panel):
    require(
        receipt(source, source) == archive.read(source / LINK),
        "different inspection or votes",
    )
    return summarize(panel, source / VOTES, INSPECT, "mean")


def summarize(panel, path, inspect, proposal, *, available=None):
    assignment = assign(panel, inspect)
    union = set(assignment.values())
    held = votes.readings(path, union)
    metrics = ("visible", "match", "intact", "useful", "unknown")
    passed = {}
    scores = {}
    for name in inspect:
        labels = [held[assignment[i, name]] for i in SCENES]
        flags = {
            k: np.array([sum(row[k] for row in item.values()) >= 2 for item in labels])
            for k in metrics
        }
        if available is not None:
            flags["useful"] &= available[name]
        passed[name] = flags["useful"]
        scores[name] = {
            **color.summary(passed[name]),
            **{k: int(values.sum()) for k, values in flags.items()},
        }
        if available is not None:
            scores[name]["by_block"] = passed[name].reshape(4, 16).sum(1).tolist()
            scores[name]["missing"] = int((~available[name]).sum())
    for name, flags in passed.items():
        scores[name][proposal + "_wins"] = int((passed[proposal] & ~flags).sum())
        scores[name][proposal + "_losses"] = int((flags & ~passed[proposal]).sum())
    return {"distinct_pairs": len(union), "counts": scores}


def decision(numeric, seen, checks):
    def gain(counts, metric):
        return all(
            counts["mean"][metric] > counts[x][metric]
            for x in ("direct", "palette", "mean_neutral")
        )

    stock = numeric["stock"]
    numerical = {
        "reference": all(
            checks[str(a)]["working"] == (a == 1.0) for a in readout.DOSES
        ),
        "specific": not (stock["exact"]["other"] or stock["mean"]["other"]),
        "clean": stock["exact"]["working"] == 3,
        "enough": stock["mean"]["working"] >= 2,
        "gain": gain(stock, "working"),
    }
    inspection = {
        "clean": seen["exact"]["working"],
        "enough": seen["mean"]["working"],
        "gain": gain(seen, "useful"),
        "identity": seen["identity"]["useful"] <= 8,
    }
    return {
        "numerical": numerical,
        "visual": inspection,
        "passes": all(numerical.values()) and all(inspection.values()),
    }


def numerical(rows, goals, panel, gram, values):
    controls = {
        str(a): standards.visible(panel, "cyan", values[f"cyan-{a}"])
        for a in readout.DOSES
    }
    by_arm = {"fast": {}, "stock": {}}
    for j, (case, learner, seed, w) in enumerate(rows):
        result = standards.visible(panel, "cyan", values[str(j)])
        result.update(seed=seed, wrong=standards.wrong(gram, goals, "cyan", w))
        arm = by_arm[learner].setdefault(
            case.target, {"fits": [], "working": 0, "other": 0, "passing": 0}
        )
        arm["fits"].append(result)
        arm["working"] += int(result["working"])
        arm["other"] += int(bool(result["wrong"]))
        arm["passing"] += result["passing"]
    return by_arm, controls


def evaluate(source):
    data = checked(source)
    by_arm, controls = numerical(*data)
    seen = visual(source, data[2])
    return {
        "controls": controls,
        "fits": by_arm,
        "visual": seen,
        "decision": decision(by_arm, seen["counts"], controls),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "evaluate"))
    p.add_argument("out", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "evaluate":
        study.dump(args.out / "moonprint.json", evaluate(args.source))
    elif args.inputs:
        measure(args.out, args.source, args.inputs)
    else:
        p.error("--inputs must name the private archive")
