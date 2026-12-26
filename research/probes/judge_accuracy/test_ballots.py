"""Offline packet and vote round trip with generated solid-color fixtures."""

import copy

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from .ballots import QUESTIONS, prepare, summarize
from .panels import read


def example(root):
    for i, colour in enumerate(("black", "white", "blue")):
        Image.new("RGB", (5, 5), colour).save(root / f"source-{i}.png")
    return dict(
        id="hidden-scene",
        group="group-id",
        model="hidden-v1",
        request="Warm light </script>",
        source="source-0.png",
        edits={
            "secret-1": dict(file="source-1.png", scores={"reader": 0.9, "constant": 0.2}),
            "secret-2": dict(file="source-2.png", scores={"reader": 0.1, "constant": 0.2}),
        },
    )


def votes(key, choice, reviewer="reviewer1"):
    return dict(
        batch=key["batch"],
        reviewer=reviewer,
        answers={k: dict.fromkeys(QUESTIONS, choice) for k in key["trials"]},
    )


def test_blinding_and_order_swap(tmp_path):
    case = example(tmp_path)
    keys = []
    for i in range(2):
        path = tmp_path / str(i)
        assert prepare([case], tmp_path, path, "sample", reverse=bool(i)) == 1
        html = (path / "review/index.html").read_text()
        assert "Warm light" in html
        for s in (
            "hidden-v1",
            "source-0",
            "secret-1",
            "scores",
            "hidden-scene",
            "Warm light </script>",
        ):
            assert s not in html
        assert len(list((path / "review").glob("*.png"))) == 3
        key = read(path / "key.json")
        keys.append(key)
        trial = list(key["trials"].values())[0]
        result = summarize(
            key, [votes(key, "left" if trial["items"][0] == "secret-1" else "right")]
        )
        assert len(result) == 8
        for record in result:
            assert record["agreement"] == (0.5 if record["judge"] == "constant" else 1)
    assert keys[0]["batch"] != keys[1]["batch"]
    assert (
        next(iter(keys[0]["trials"].values()))["items"]
        == next(iter(keys[1]["trials"].values()))["items"][::-1]
    )
    with pytest.raises(ValueError, match="batch"):
        summarize(keys[0], [votes(keys[1], "left")])


def test_disputes_are_distinct_from_ties_and_missing(tmp_path):
    prepare([example(tmp_path)], tmp_path, tmp_path / "study", "sample")
    k = read(tmp_path / "study/key.json")
    left = votes(k, "left")
    right = votes(k, "right", "reviewer2")
    tie = votes(k, "tie", "reviewer3")
    unreadable = votes(k, "unreadable", "reviewer4")
    for kind, ballots in [
        ("disputed", [left, right, tie]),
        ("tie", [tie]),
        ("unreadable", [unreadable]),
    ]:
        assert all(row[kind] == 1 and row["agreement"] is None for row in summarize(k, ballots))
    assert summarize(k, [left, right, votes(k, "left", "third")]) == summarize(k, [left])
    with pytest.raises(ValueError, match="duplicate"):
        summarize(k, [left, left])
    with pytest.raises(ValueError, match="unexpected"):
        summarize(k, [{**left, "answers": {}}])
    with pytest.raises(ValueError, match="invalid"):
        summarize(k, [votes(k, "abstention")])


def test_mixed_models_metadata_and_incomplete_scores_rejected(tmp_path):
    case = example(tmp_path)
    for i, change in enumerate(({"model": "other"}, {"scores": {"reader": 1.0}})):
        invalid = copy.deepcopy(case)
        invalid["edits"]["secret-2"].update(change)
        with pytest.raises(ValueError, match="mixed|unmatched"):
            prepare([invalid], tmp_path, tmp_path / str(i), "sample")
    info = PngInfo()
    info.add_text("generator", "private-prompt")
    Image.new("RGB", (4, 4)).save(tmp_path / "source-0.png", pnginfo=info)
    with pytest.raises(ValueError, match="metadata"):
        prepare([case], tmp_path, tmp_path / "meta", "sample")
