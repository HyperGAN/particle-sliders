"""Replay the published development board or evaluate one proposed slider.

Only the Python standard library is needed for 'example' and 'validate'.
Numeric work uses one visible CUDA GPU. No generator or checkpoint is needed
for 'verify' or 'score'. The separate 'images' command measures actual PNGs.
"""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
PINS = {
    "fur": "74350abcd7af9abce7c90034496775083e197215f1ef7d5f105af75acf23d77f",
    "glass": "a5f400fe6273a62a064e3b47bbce52c3c50f0590bb51a9b4968717118dfa86e1",
    "reference": "bec8afce5f843a22e3fddb9b05e54cebd1784e701dfd6f4845833e7b0226dda3",
    "scenes": "a5fb46bb53c18df144d64e36dc18d12e14cb6ea6ccba999322f6187982b62e37",
}
TASKS = ("fur", "glass")
DIALS = ("dial050", "dial075", "dial090", "raw", "dial110", "dial125", "dial150")
KINDS = ("weights", "timing", "combined")
MEASURES = ("m", "m2", "gram", "cls", "edge", "low", "patch", "clip")
FIELDS = ("key", "seed", "sha", *MEASURES)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unique(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"Duplicate JSON key {k}")
        result[k] = v
    return result


def load(name):
    b = (DATA / (name + ".json")).read_bytes()
    require(
        hashlib.sha256(b).hexdigest() == PINS[name], f"Published {name} data changed"
    )
    return json.loads(b, object_pairs_hook=unique)


def records(task):
    a = load(task)
    require(tuple(a["fields"]) == FIELDS, "Unknown data layout")
    return {
        k: [dict(zip(FIELDS, v, strict=True)) for v in rows]
        for k, rows in a["rows"].items()
    }


def save(file, obj):
    body = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with file.open("x", encoding="utf-8") as f:
        f.write(body)


def validate_rows(rows, task, label):
    def fail(msg):
        return f"{task}/{label} — {msg}"

    require(isinstance(rows, list) and len(rows) == 12, fail("need exactly 12 rows"))
    for row, scene in zip(rows, load("scenes")[task], strict=True):
        require(isinstance(row, dict) and set(row) == set(FIELDS), fail("wrong fields"))
        require(
            type(row["seed"]) is int
            and (row["key"], row["seed"]) == (scene["key"], scene["seed"]),
            fail("wrong prompt order or seed"),
        )
        require(
            isinstance(row["sha"], str) and re.fullmatch("[0-9a-f]{64}", row["sha"]),
            fail("expected a decoded RGB SHA-256"),
        )
        for field in MEASURES:
            value = row[field]
            require(
                type(value) in (int, float) and math.isfinite(value),
                fail(f"bad {field}"),
            )
            lo, hi = (-400.001, 400.001) if field in ("m", "m2") else (-0.0001, 2.0001)
            require(lo <= value <= hi, fail(f"{field} outside possible range"))


def validate(entry):
    keys = {"id", "kind", "panel", "rows"}
    require(
        isinstance(entry, dict) and entry.get("panel") in ("reference", "independent"),
        "Unknown panel",
    )
    independent = entry["panel"] == "independent"
    if independent:
        keys.add("controls")
    require(set(entry) == keys, f"Expected fields {sorted(keys)}")
    key = entry["id"]
    require(
        isinstance(key, str) and re.fullmatch("[a-z][a-z0-9-]{1,62}", key),
        "Use a distinct lowercase method ID",
    )
    require(key not in records("fur") and key != "off", "ID is reserved")
    require(entry["kind"] in KINDS, "Classify as weights, timing or combined")
    require(set(entry["rows"]) == set(TASKS), "Both tasks are required")
    if independent:
        require(set(entry["controls"]) == set(TASKS), "Need both sets of controls")
    for t in TASKS:
        validate_rows(entry["rows"][t], t, key)
        if independent:
            require(
                set(entry["controls"][t]) == set(DIALS),
                "Supply all seven ordinary dials",
            )
            for k in DIALS:
                validate_rows(entry["controls"][t][k], t, k)
    return entry


def example():
    return {
        "id": "example-paired",
        "kind": "weights",
        "panel": "reference",
        "rows": {t: records(t)["surg-paired"] for t in TASKS},
    }


def image_entry(args):
    import measure

    obj = {
        "id": args.id,
        "kind": args.kind,
        "panel": "independent" if args.independent else "reference",
        "rows": {},
    }
    if args.independent:
        obj["controls"] = {}
    model = measure.Measure(secondary=True)
    for t, scenes in load("scenes").items():

        def read(label, t=t, scenes=scenes):
            return [
                measure.read(args.root / t / label / (s["key"] + ".png"))
                for s in scenes
            ]

        off = read("off")
        require(all(x.shape == (512, 512, 3) for x in off), "Expected 512 × 512 RGB")
        if not args.independent:
            for tag, imgs in (("off", off), ("raw", read("raw"))):
                require(
                    all(
                        measure.pixel_hash(x) == s[tag + "_sha256"]
                        for x, s in zip(imgs, scenes, strict=True)
                    ),
                    f"{t}/{tag} does not match the published control. Use independent with your own control sweep.",
                )
        reference = model.encode(off, t)

        def arm(label, t=t, reference=reference, scenes=scenes, read=read):
            imgs = read(label)
            require(
                all(x.shape == (512, 512, 3) for x in imgs), "Expected 512 × 512 RGB"
            )
            d = measure.convert(measure.distances(reference, model.encode(imgs, t)))
            return [
                dict(key=s["key"], seed=s["seed"], sha=measure.pixel_hash(x), **v)
                for s, x, v in zip(scenes, imgs, d, strict=True)
            ]

        obj["rows"][t] = arm("candidate")
        if args.independent:
            obj["controls"][t] = {k: arm(k) for k in DIALS}
    return validate(obj)


def compute(rows, labels):
    import report
    import torch

    values = {k: report.tensor(rows[k]) for k in [*DIALS, *labels]}
    base = values["raw"]
    require(
        bool((base.mean(0) > 0).all()),
        "Inconclusive ordinary reference. Report raw values separately.",
    )
    groups, names = report.population(rows["raw"])
    rng = torch.Generator(device=report.DEVICE).manual_seed(33312)
    samples = torch.randint(
        len(names), (20000, len(names)), device=report.DEVICE, generator=rng
    )
    curve = report.control(
        base, values, [(1.0 if k == "raw" else int(k[4:]) / 100, k) for k in DIALS]
    )
    result = {}
    for k in labels:
        rec = report.compare(base, values[k], groups, samples)
        result[k] = {
            "summary": {
                h: rec["ratio"][h] for h in ("strength", "vit", "rn", "gram", "cls")
            },
            "intervals": {h: rec["ratio_ci"][h] for h in ("strength", "gram", "cls")},
            "valid_resamples": rec["positive_resamples"],
            "counts": report.joint_counts(base, values[k], [values[a] for a in DIALS]),
            "matches": curve[k],
        }
    return result


def check(actual, expected, where):
    if isinstance(expected, dict):
        require(set(expected) == set(actual), where)
        for k, v in expected.items():
            check(actual[k], v, where + "/" + k)
    elif isinstance(expected, list):
        require(len(actual) == len(expected), where)
        for x, y in zip(actual, expected, strict=True):
            check(x, y, where)
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, abs_tol=1e-8, rel_tol=1e-8), where)
    else:
        require(actual == expected, where)


def verify():
    ref = load("reference")
    for t in TASKS:
        rows = records(t)
        require(
            set(rows) == set(ref[t]) | {"dial104", "dial119"} and len(ref[t]) == 92,
            "Unexpected method set",
        )
        for k, row in rows.items():
            validate_rows(row, t, k)
        results = compute(rows, ref[t])
        for k, rec in results.items():
            expected = ref[t][k]
            payload = [dict(v, name=k, task=t) for v in rows[k]]
            require(
                hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
                == expected["measurement_sha256"],
                f"Unexpected measurements {t}/{k}",
            )
            check(rec, {f: expected[f] for f in rec}, t + "/" + k)
        print(
            f"{t} — verified 85 variants and 7 controls, including intervals, counts and dial matches"
        )
    demo = score(validate(example()), quiet=True)
    for t in TASKS:
        target = ref[t]["surg-paired"]
        check(
            demo["tasks"][t], {k: target[k] for k in demo["tasks"][t]}, t + "/example"
        )
    print("Example submission reproduces Paired on both tasks")


def score(entry, quiet=False):
    key = entry["id"]
    output = {k: entry[k] for k in ("id", "kind", "panel")}
    output["tasks"] = {}
    if not quiet:
        print(
            f"Provisional · {key} · {entry['kind']} · {entry['panel']} · numeric evidence only"
        )
        print("| Concept | Wins | After | Effect | Layout | Whole | Matched |")
        print("|---|---:|---:|---:|---:|---:|---:|")
    for t in TASKS:
        controls = (
            entry["controls"][t] if entry["panel"] == "independent" else records(t)
        )
        a = compute({**controls, key: entry["rows"][t]}, [key])[key]
        output["tasks"][t] = a
        if not quiet:
            c = a["counts"]
            m = a["summary"]
            b = a["matches"]
            match = f"{b[0]['drift_relative']:.2f}" if len(b) == 1 else "—"
            print(
                f"| {t} | {c['stronger_and_closer']} | {c['benefit_survives_any_dial']} | {m['strength']:.2f} | {m['gram']:.2f} | {m['cls']:.2f} | {match} |"
            )
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd", required=True)
    commands.add_parser(
        "verify", help="recompute the published 85 × 2 table and example"
    )
    commands.add_parser(
        "example", help="export a measured Paired example"
    ).add_argument("out", type=Path)
    commands.add_parser(
        "validate", help="validate an entry without a GPU"
    ).add_argument("file", type=Path)
    run = commands.add_parser("score", help="score a validated JSON entry on CUDA")
    run.add_argument("file", type=Path)
    run.add_argument(
        "--out", type=Path, help="save all counts, contrasts, intervals and matches"
    )
    im = commands.add_parser(
        "images", help="create a measured entry from 512 × 512 RGB PNGs"
    )
    im.add_argument("root", type=Path)
    im.add_argument("out", type=Path)
    im.add_argument("--id", required=True)
    im.add_argument("--kind", choices=KINDS, required=True)
    im.add_argument(
        "--independent",
        action="store_true",
        help="measure your own seven control dials",
    )
    a = p.parse_args()
    if a.cmd == "example":
        save(a.out, validate(example()))
        return
    if a.cmd in ("score", "validate"):
        entry = validate(json.loads(a.file.read_bytes(), object_pairs_hook=unique))
        if a.cmd == "validate":
            print("Schema valid for 24 rows. This does not verify image provenance.")
            return
    import torch

    require(
        __debug__ and torch.cuda.device_count() == 1,
        "Use standard Python with exactly one CUDA GPU visible",
    )
    if a.cmd == "verify":
        verify()
    elif a.cmd == "images":
        save(a.out, image_entry(a))
    else:
        result = score(entry)
        if a.out:
            save(a.out, result)


if __name__ == "__main__":
    main()
