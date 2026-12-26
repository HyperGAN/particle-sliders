"""Does changing the frame help supply a scarce, small anatomical effect?"""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from ..policy import COUNT
from . import ink, portrait, render, votes
from .simulate import DATA


def jobs():
    require(
        archive.read(DATA / "iris-prompts.json") == portrait.lock(),
        "portrait prompts changed",
    )
    return list(portrait.jobs())


def menu(panel, shot):
    return [
        (i, panel, k)
        for i in portrait.indices(panel, shot)
        for k in range(len(portrait.CUES))
    ]


def grades(source):
    result = {}
    for i, e, k, name, *rest in votes.records(source / "iris-reader.csv", votes.HEAD):
        key = int(i), e, int(k)
        require(key not in result and name == "d", "bad selector row")
        values = tuple(map(int, rest))
        require(
            all(-1 <= v <= m for v, m in zip(values, (2, 2, 1, 1), strict=True)),
            "invalid grade",
        )
        result[key] = values
    require(result.keys() == {q for q in jobs() if q[1] != "off"}, "missing portrait")
    return result


def lock(table):
    return {
        panel: {
            shot: [list(k) for k in ink.choose(menu(panel, shot), table)]
            for shot in portrait.SHOTS
        }
        for panel in portrait.PANELS
    }


def select(out, source, cache=None):
    selection = lock(grades(source))
    if cache is not None:
        study.dump(out / "iris-source.json", render.verify_cache(cache, jobs()))
    study.dump(out / "iris-lock.json", selection)


def verified(source):
    table = grades(source)
    choices = lock(table)
    require(
        choices == archive.read(source / "iris-lock.json"), "different portrait choices"
    )
    return table, choices


def evaluate(source):
    reviewer, selection = verified(source)
    held = votes.readings(source / "iris-votes.csv", reviewer)

    def eligible(key):
        off, on, match, intact = reviewer[key]
        return 0 <= off < on and match == intact == 1

    def counts(keys):
        def majority(q, field):
            return sum(v[field] for v in held[q].values()) >= 2

        return {
            "pairs": len(keys),
            "unknown_votes": sum(v["unknown"] for q in keys for v in held[q].values()),
            "individual": {
                name: sum(held[q][name]["useful"] for q in keys)
                for name in votes.READERS
            },
            **{
                field: sum(majority(q, field) for q in keys)
                for field in ("visible", "match", "intact", "unknown", "useful")
            },
        }

    def group(panels):
        result = {}
        scenes = {}
        for shot in portrait.SHOTS:
            options = [k for p in panels for k in menu(p, shot)]
            chosen = [tuple(k) for p in panels for k in selection[p][shot]]
            scenes[shot] = {
                (p, portrait.parts(i)[2])
                for i, p, k in options
                if sum(v["useful"] for v in held[i, p, k].values()) >= 2
            }
            ready = {(i, p) for i, p, k in options if eligible((i, p, k))}
            result[shot] = {
                "renders": len(options) + len(panels) * portrait.N,
                "slots": COUNT * len(panels),
                "eligible_pairs": sum(eligible(key) for key in options),
                "eligible_scenes": len(ready),
                "complete_collections": sum(
                    len(selection[p][shot]) == COUNT for p in panels
                ),
                "selected": counts(chosen),
                "available": counts(options),
                "by_cue": [
                    counts([q for q in options if q[2] == k])
                    for k in range(len(portrait.CUES))
                ],
                "distinct_useful_scenes": len(scenes[shot]),
                "ceiling": sum(
                    min(COUNT, sum(b == p for b, _ in scenes[shot])) for p in panels
                ),
            }
        result["change"] = {
            "useful_slots": result["macro"]["selected"]["useful"]
            - result["portrait"]["selected"]["useful"],
            "scenes_gained": len(scenes["macro"] - scenes["portrait"]),
            "scenes_lost": len(scenes["portrait"] - scenes["macro"]),
        }
        return result

    panels = {p: group([p]) for p in portrait.PANELS}
    full = group(portrait.PANELS)
    return {
        "overall": full,
        "panels": panels,
        "more_framing_tests": (
            full["change"]["useful_slots"] >= 4
            and all(
                t["change"]["useful_slots"] >= 0
                and t["change"]["scenes_gained"] > t["change"]["scenes_lost"]
                for t in panels.values()
            )
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("render", "select", "evaluate"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--source", type=Path, default=DATA)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.stage == "render":
        if not args.cache or not args.model:
            parser.error("provide --cache and --model")
        render.verify_model(args.model)
        render.collect(args.model, args.cache, jobs())
    elif args.stage == "select":
        select(args.out, args.source, args.cache)
    else:
        study.dump(args.out / "iris.json", evaluate(args.source))
