"""Separate missed opportunities from useful duplicates and explicit defects."""

import pytest

from .. import archive, transfer
from . import supply

pytestmark = pytest.mark.research


def test_archive_partitions_and_gate_precedence():
    rows = archive.load()
    before = list(map(archive.valid, rows))
    stages = supply.sets(rows)
    assert len(stages["valid"]) == 236
    assert len(stages["all"]) == 702
    assert len(stages["all"] - stages["ambiguous"]) == 35
    assert all(
        stages[a] <= stages[b]
        for a, b in zip(supply.STAGES[:-1], supply.STAGES[1:], strict=True)
    )
    assert list(map(archive.valid, rows)) == before
    r = dict(rows[0], boss=0.0, quality=0.0, candidate_structure="fail")
    assert supply.admission(r) == "all"
    assert supply.admission(dict(r, candidate_structure="ambiguous")) == "ambiguous"
    assert supply.admission(dict(r, candidate_structure="pass")) == "structure"


def test_sibling_is_not_a_new_slot_and_cap_is_per_concept():
    full = {("a", i, k) for i in range(24) for k in (1, 2, 3)}
    selected = full | {("b", 3, 1), ("b", 3, 2)}
    pools = {stage: selected for stage in supply.STAGES}
    pools["valid"] = pools["floor"] = full
    results = supply.limits(pools, selected)
    assert results["stages"]["all"]["useful_scenes"] == 25
    assert results["stages"]["all"]["ceiling"] == 17
    assert results["potential_beyond_valid"] == 1
    assert results["missing_from_all"] == 15


def test_fresh_readers_and_complete_votes():
    rows = archive.load()

    def grade(answer):
        return {
            "effect": True,
            "match": answer,
            "intact": True,
            "useful": answer,
            "unknown": False,
        }

    labels = {
        role: {transfer.key(r): grade(role != "v") for r in rows}
        for role in supply.ROLES
    }
    reference = supply.audit(rows, labels, set())
    assert reference["both_new"]["stages"]["all"]["ceiling"] == 0
    assert reference["majority"]["stages"]["all"]["ceiling"] == 80
    assert reference["agreement_with_previous"]["new_only"] == 236
    assert reference["split"] == 702 and reference["readings_with_unknowns"] == 0
    partition = reference["majority"]["categories"].values()
    assert sum(g["options"] for g in partition) == len(rows)


def test_frozen_results_replay_every_held_answer():
    from . import inspect_pairs, limited

    evaluations = (
        (supply.evaluate, "supply.json"),
        (inspect_pairs.evaluate, "checks-test.json"),
        (limited.freeze, "limited-lock.json"),
        (limited.evaluate, "limited.json"),
    )
    for evaluate, path in evaluations:
        assert evaluate(supply.DATA) == archive.read(supply.DATA / path)
    report = supply.evaluate(supply.DATA)["overall"]["majority"]
    stages = report["stages"]
    assert stages["valid"]["options"] == 236
    assert stages["all"]["options"] == 702
    assert stages["all"]["ceiling"] + report["missing_from_all"] == 80
    assert sum(c["options"] for c in report["categories"].values()) == 702


def test_slot_figure_counts_each_scene_once():
    import xml.etree.ElementTree as xml

    from . import chart

    svg = chart.chart(supply.DATA)
    assert svg == (supply.DATA / "supply.svg").read_text()
    slots = [
        r
        for r in xml.fromstring(svg).iter("{http://www.w3.org/2000/svg}rect")
        if r.attrib["width"] == "26"
    ]
    assert len(slots) == len(chart.NAMES) * 16
    assert [
        sum(x.attrib["fill"] == color for x in slots) for color, _ in chart.KEY
    ] == [24, 5, 10, 8, 33]
