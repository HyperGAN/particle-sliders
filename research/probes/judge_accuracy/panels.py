"""Bind human editing panels and archived native slider comparisons to image bytes."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

from .splits import normalized

HERE = Path(__file__).resolve().parent
READINGS = HERE.parents[2] / "docs/formulation-leaderboard"
NATIVE = {
    "sunlight": ("sunlight-unseen-visual-confirmation", "sunlight-three-recipes"),
    "gravity": ("gravity-confirmation-visual-audit", "gravity-three-recipes"),
    "prismatic": ("prismatic-motion-echoes-blind-effect-reading", None),
    "cyanotype": ("moonprint-cyanotype-blind-effect-reading", None),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(value, message):
    if not value:
        raise ValueError(message)


def put(folder, data, expected=None):
    key = hashlib.sha256(data).hexdigest()
    require(expected is None or key == expected, "render digest mismatch")
    path = folder / key
    if not path.exists():
        path.write_bytes(data)
    return key


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def editreward(root, images):
    import pyarrow.parquet as pq

    cases = {}
    pairs = set()
    for line in (HERE / "editreward.sha256").read_text().splitlines():
        expected, name = line.split()
        path = root / name
        require(file_hash(path) == expected, f"shard changed: {name}")
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for r in batch.to_pylist():
                uid = r["id"].split("_")[0]
                off = put(images, r["source_image"]["bytes"])
                k = r["num_candidates"]
                case = cases.setdefault(
                    uid,
                    dict(id=uid, off=off, request=r["instruction"], k=k, edits={}, preferences={}),
                )
                require(
                    (case["off"], case["request"], case["k"]) == (off, r["instruction"], k),
                    f"inconsistent panel {uid}",
                )
                a, b = r["comparison_type"][0], r["comparison_type"][-1]
                require((uid, a, b) not in pairs, f"duplicate comparison {uid}")
                pairs.add((uid, a, b))
                rank = r["ranking"]
                require(
                    rank in (a + ">" + b, b + ">" + a, a + "=" + b, b + "=" + a), f"bad rank {uid}"
                )
                case["preferences"][a + b] = 0 if "=" in rank else (1 if rank[0] == a else -1)
                for i, letter in enumerate([a, b], start=1):
                    cand = dict(
                        image=put(images, r[f"candidate_{i}"]["bytes"]),
                        model=r[f"model_{i}"],
                        overall=r[f"overall_score_{i}"],
                        effect=r[f"instruction_following_{i}"],
                        quality=r[f"visual_quality_{i}"],
                    )
                    require(
                        case["edits"].setdefault(letter, cand) == cand,
                        f"inconsistent candidate {uid}/{letter}",
                    )
    require((len(cases), len(pairs)) == (431, 1471), "incomplete corpus")
    for case in cases.values():
        letters = "ABCD"[: case.pop("k")]
        require(set(case["edits"]) == set(letters), "missing candidate")
        require(
            set(case["preferences"]) == {a + b for a, b in itertools.combinations(letters, 2)},
            "missing comparison",
        )
    return cases


def native(root, images):
    cases = {}
    for vibe, (audit, study) in NATIVE.items():
        receipt = read(READINGS / f"anima-{audit}.json")
        source = read(READINGS / f"anima-{study}.json") if study else receipt
        panel = receipt.get("assessment", receipt.get("confirmation", receipt))
        require("single AI visual reader" in panel["reader"], "reference type changed")
        for arm, rows in panel["measurements"].items():
            meta = source["arms"][arm]
            (run,) = root.glob("*/" + meta["job"])
            sweep = read(run / "effect-transition.json")
            binding = read(run / "comparison.json")
            require(
                sweep["inputs_sha256"] == binding["inputs_sha256"] == panel["inputs"]
                and sweep["raw_sha256"] == meta["raw"],
                "wrong job or training inputs",
            )
            require(
                sweep["provider"]["provider"] == "TrainingReader"
                and sweep["provider"]["settings"]
                == "db56d1fe7f3376d368d932bff745976f783660ddfc172efa2137274ccfe8878a",
                "changed reader",
            )
            spec = read(run / "spec.json")
            scenes = {s["id"]: s for s in spec["confirmation"]}
            originals = read(Path(binding["inputs"]) / "comparison-panels.json")
            renders = {
                read(p)["image"]["sha256"]: p.with_name("image.png")
                for p in (run / "images").glob("*/render.json")
            }
            for scene, row in rows.items():
                uid = vibe + "/" + scene
                off_ref = originals[scene]["off"]
                off = put(images, Path(off_ref["path"]).read_bytes(), off_ref["sha256"])
                neutral = normalized(scenes[scene]["neutral"])
                header = dict(
                    id=uid,
                    off=off,
                    request=spec["vibe"],
                    seed=scenes[scene]["seed"],
                    scene_hash=hashlib.sha256(neutral.encode()).hexdigest(),
                    vibe=vibe,
                )
                case = cases.setdefault(uid, dict(**header, edits={}))
                require(all(case[k] == v for k, v in header.items()), "shared OFF mismatch")
                for strength, field in [("half", "half_selected"), ("full", "selected")]:
                    record = sweep["doses"][field]["rows"][scene]
                    require(
                        record["off_sha256"] == off
                        and record["off"] == row["studio"]["off"]
                        and record["on"] == row["studio"][strength],
                        f"reader mismatch {uid}",
                    )
                    key = record["on_sha256"]
                    put(images, renders[key].read_bytes(), key)
                    case["edits"][arm + "/" + strength] = dict(
                        image=key,
                        model="anima",
                        studio=record["on"],
                        off_score=record["off"],
                        level=row[strength],
                        off_level=row["off"],
                    )
    require(
        len(cases) == 56 and all(len(c["edits"]) == 6 for c in cases.values()),
        "incomplete Anima panel",
    )
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=("native", "editreward"))
    parser.add_argument("root", type=Path)
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    images = args.cache / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = dict(native=native, editreward=editreward)[args.corpus](args.root, images)
    print(args.corpus, len(rows), "panels", sum(len(c["edits"]) for c in rows.values()), "edits")
    (args.cache / f"{args.corpus}.json").write_text(
        json.dumps(rows, sort_keys=True, indent=2) + "\n"
    )
