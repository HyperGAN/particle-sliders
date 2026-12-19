"""Joins for the frozen Boss panels, legacy image teacher trials and #251 collections."""

import math
from collections import Counter

from inputs import digest


def boss(e, base, compare, outputs):
    panels = e.read(base / "cohort-retest/panels.json")
    off = {case["id"]: e.verify(case["off"]) for case in panels["cases"]}
    historic = (
        base.parent / "anima-final-boss-vibe12-20261124/metric-calibration/design-range"
    )
    e.load(
        [
            base / "working-metric/judgments",
            base / "cohort-retest/judgments",
            base / "teachers/judgments",
            *sorted(historic.glob("receipts*")),
        ]
    )
    boards = {}
    for filename in ("working-results.json", "board-results.json"):
        publication = e.read(base / "gallery" / filename)
        boards[filename] = {item["name"]: item for item in publication["entries"]}
    seen = {name: set() for name in boards}
    panel_count = 0
    conflicting_outputs = set()
    for folder in ("working-search", "board-search"):
        for phase in ("search", "ranking"):
            for path in sorted((base / folder).glob(f"*/{phase}/*.json")):
                panel = e.read(path)
                run = str(path.parent.relative_to(base))
                runs = [run]
                if phase == "ranking":
                    arm = path.parents[1].name
                    for board, members in boards.items():
                        item = members.get(arm)
                        if (
                            item
                            and panel["score"] is not None
                            and item["alpha"] == panel["alpha"]
                            and math.isclose(
                                item["score"], 100 * panel["score"], abs_tol=1e-8
                            )
                        ):
                            runs.append(board)
                            seen[board].add(arm)
                panel_count += 1
                for scene, row in panel["rows"].items():
                    on = e.verify(row["on"])
                    before = off[scene]
                    for role, images, value in [
                        ("boss_distinction", (before, on), row.get("boss")),
                        ("boss_distinction", (before, before), row.get("original")),
                        ("one_figure", (before, on), row.get("one_figure")),
                        ("figure", (on,), row.get("figure")),
                        ("recolored", (before, on), row.get("recolored")),
                    ]:
                        matches = e.matches(images, role, value)
                        for name in runs:
                            compare.add(name, role, matches)
                        if (
                            role == "boss_distinction"
                            and before != on
                            and images == (before, on)
                            and len(matches) == 1
                            and row.get("case") is not None
                        ):
                            point = {
                                "effect": value,
                                "group": scene,
                                "reference": row["case"],
                            }
                            if on in outputs and outputs[on] != point:
                                conflicting_outputs.add(on)
                                del outputs[on]
                            if on not in conflicting_outputs:
                                outputs[on] = point
                    for name in runs:
                        # The per-panel scalar does not identify the set of native tile requests.
                        compare.add(name, "broken_drawing (tile aggregation)", ())
                for pair in panel.get("pairs") or []:
                    if not pair:
                        continue
                    for side in ("forward", "reverse"):
                        ref = pair.get(side) or {}
                        order = tuple(pair["images"][:: 1 if side == "forward" else -1])
                        matched = [
                            item["questions"]
                            for item in e.by_request[(ref.get("receipt"), "repeat")]
                            if item["images"] == order
                            and all(i in e.media for i in order)
                            and item["value"] == ref["value"]
                        ]
                        for name in runs:
                            compare.add(name, "repeat", matched)
    for name, members in boards.items():
        for arm in members.keys() - seen[name]:
            compare.add(name, "unlinked member: " + arm, ())
    return {
        "panels": panel_count,
        "conflicting_output_references_excluded": len(conflicting_outputs),
        "leaderboard_members": {
            b: {"matched": len(seen[b]), "published": len(members)}
            for b, members in boards.items()
        },
    }


def trial(e, root, compare, outputs, admissions, attempts):
    e.load([root / "readings"])
    progress = e.read(root / "teacher-progress.json")
    # This historical program gated case >= .35 and took the maximum viable option.
    # It predates TeacherAdmission; treating successive rounds as increasing K would be wrong.
    if "admission" in progress:
        raise ValueError("this adapter is scoped to the fixed-cutoff 2026-11-27 runs")
    chosen = set()
    conflicting_outputs = set()

    def join(row, scene, run):
        before, on = (e.verify(row[k]) for k in ("off", "on"))
        for role, ids, value in [
            ("effect", (before, before), row["original"]),
            ("effect", (before, on), row["effect"]),
            ("figure", (on,), row.get("figure")),
            ("one_figure", (before, on), row.get("one_figure")),
            ("recolored", (before, on), row.get("recolored")),
        ]:
            compare.add(run, role, e.matches(ids, role, value))
        compare.add(run, "broken_drawing (tile aggregation)", ())
        if before != on and len(e.matches((before, on), "effect", row["effect"])) == 1:
            point = {"effect": row["effect"], "group": scene, "reference": row["case"]}
            if on in outputs and outputs[on] != point:
                conflicting_outputs.add(on)
                del outputs[on]
            if on not in conflicting_outputs:
                outputs[on] = point
        return before, on

    for record in progress["attempts"]:
        scene = record["scene"]
        suffix = f"{scene}-{record['attempt']}.json"
        candidates = e.read(root / "candidates" / suffix)
        scores = e.read(root / "judgments" / suffix)
        if (
            scores["candidates"] != digest(candidates)
            or candidates["seed"] != record["seed"]
        ):
            raise ValueError("candidate set changed")
        for option in scores["options"]:
            row = option["reading"]
            before, on = join(row, scene, "teacher admission")
            if option["positive"] == record.get("chosen"):
                kept = progress["kept"][scene]
                if (
                    kept["positive_image"]["sha256"] != on
                    or kept["case"] != row["case"]
                    or scene in chosen
                ):
                    raise ValueError("admission differs from kept output")
                chosen.add(scene)
                admissions.append((kept["case"], 0.35))
        if (
            scores["options"]
            and len(e.matches((before, before), "effect", row["original"])) == 1
        ):
            attempts.append(
                (len(scores["options"]), 0.35, False, before, row["original"])
            )
    if chosen != progress["kept"].keys():
        raise ValueError("missing kept teacher")
    for path in [
        *sorted((root / "search").glob("*.json")),
        root / "ranking.json",
        root / "confirmation.json",
    ]:
        if path.is_file():
            doc = e.read(path)
            run = "alpha search" if path.parent.name == "search" else path.stem
            for scene, row in doc["rows"].items():
                join(row, scene, run)
            for pair in doc.get("pairs", []):
                x, y = [doc["rows"][s]["on"]["sha256"] for s in pair["cases"]]
                values = []
                for order in ((x, y), (y, x)):
                    values.append(
                        [
                            i
                            for i in e.readings.values()
                            if i["images"] == order and i["role"] == "repeat"
                        ]
                    )
                valid = [
                    a["questions"]
                    for a in values[0]
                    for b in values[1]
                    if a["questions"] == b["questions"]
                    and math.isclose(
                        (a["value"] + b["value"]) / 2, pair["repeat"], abs_tol=1e-12
                    )
                ]
                compare.add(run, "repeat", valid)
    return {
        "attempts": len(progress["attempts"]),
        "kept": len(chosen),
        "historical_cutoff": 0.35,
        "conflicting_output_references_excluded": len(conflicting_outputs),
        "cutoff_source": "21c16926d13d99966f530188508fffc5870d48d0 image_workflow.py (local launch source)",
    }


def collection(e, path, compare, outputs, expected=None):
    state = e.read(path)
    canonical = digest(state)
    if expected and canonical != expected:
        raise ValueError("collection differs from #251 audit")
    product = state["identity"]["product"]
    spec = product.get("effect") or product.get("rubric")
    checked = Counter()
    for round_ in state["rounds"]:
        for row in round_.get("ranking", []):
            for case in row["cases"]:
                for side in ("neutral", "positive"):
                    saved = case[side]
                    key = e.verify(saved["output"])
                    judgment = saved["judgment"]
                    raw = judgment["raw"]
                    answer = raw["answers"]["answer"]
                    legend = [
                        answer["legend"][str(i)] for i in range(len(answer["legend"]))
                    ]
                    if not math.isclose(
                        answer["score"] / (len(legend) - 1),
                        judgment["score"],
                        abs_tol=1e-12,
                    ):
                        raise ValueError("retained answer does not reproduce the score")
                    questions = []
                    if spec and isinstance(spec, dict):
                        if spec.get("levels") != legend:
                            raise ValueError(
                                "ordered legend differs from frozen product rubric"
                            )
                        questions = [
                            digest(
                                {
                                    "type": "score",
                                    "model": raw["model"],
                                    "question": spec["question"],
                                    "levels": legend,
                                }
                            )
                        ]
                    compare.add(
                        path.parents[1].name + "/ranked collection", "effect", questions
                    )
                    checked[side] += 1
                    if (
                        side == "positive"
                        and path.parents[1].name != "native-live-collection-v1"
                    ):
                        reply = e.media[key].read_text()
                        outputs[key] = {
                            "effect": judgment["score"],
                            "group": str(case["seed"]),
                            "features": [len(reply)],
                        }
    return {
        "file": str(path.relative_to(e.workspace)),
        "canonical_sha256": canonical,
        "matches_251": bool(expected),
        "sides": dict(checked),
        "rounds": len(state["rounds"]),
    }
