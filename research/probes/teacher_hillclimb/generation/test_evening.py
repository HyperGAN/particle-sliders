"""Archive integrity and synthetic grades. No actual session grades are needed."""

import pytest

from . import evening as e

pytestmark = pytest.mark.research


def test_budget_and_retry_schedule():
    rows = e.load()
    counts = e.replay(rows)
    assert [(c["prompts"], c["starts"], c["options"]) for c in counts.values()] == [
        (24, 162, 486),
        (22, 43, 129),
        (18, 22, 41),
        (16, 16, 27),
        (16, 16, 16),
    ]
    pending = set(range(1, 25))
    for attempt in range(12):
        batch = [r for r in rows if r["attempt"] == attempt]
        assert [r["prompt"] for r in batch[::3]] == sorted(pending)
        pending -= {r["prompt"] for r in batch if r["kept"]}
    assert len(pending) == 8
    # A neutral passing the structure and effect checks still failed on damage.
    assert rows[55 * 3]["off_broken"] > 0.5
    assert all(r["boss"] is None for r in rows if not r["measured"])


def test_mutations_rejected(tmp_path):
    path = tmp_path / "damaged"
    path.write_bytes(e.TABLE.read_bytes()[:-1])
    with pytest.raises(ValueError, match="table changed"):
        e.load(path)
    with pytest.raises(ValueError, match="qualification changed"):
        e.rebuild(tmp_path, path)
    rows = e.load()
    rows[0]["boss"] = 0
    with pytest.raises(ValueError, match="unexpected score"):
        e.replay(rows)
    rows[0]["boss"] = None
    next(r for r in rows if r["kept"])["kept"] = 0
    with pytest.raises(ValueError, match="historical"):
        e.replay(rows)


def test_selection_precedes_votes_and_uses_distinct_prompts(tmp_path):
    rows = e.load()
    options = {e.key(r) for r in rows if r["valid"]}
    images = options | {(i, 0) for i, _ in options}
    # The first treatment of start 6 shares a prompt with the teacher at 49.
    # Both sites would qualify as distinct if attempts were incorrectly pooled.
    (tmp_path / "evening-reader.csv").write_text(
        "start,option,grade\n"
        + "".join(
            f"{i},{j},{2 if (i, j) == (6, 1) else 0}\n" for i, j in sorted(images)
        )
    )
    frozen = e.evaluate(rows, tmp_path, select_only=True)
    original = set(frozen["original"])
    assert set(frozen["revised"]["valid"]) == original - {(49, 1)} | {(6, 1)}
    assert set(frozen["revised"]["eligible"]) == original

    # Most items have component-wise majorities but no complete passing vote.
    # Unknowns never pass. Two passing options for one prompt count only once.
    path = tmp_path / "evening-paired.csv"
    with path.open("w") as file:
        file.write("start,option,reader,off,on,match,intact\n")
        for i, j in sorted(options):
            votes = ("0,1,1,1", "0,2,0,1", "0,2,1,-1")
            if (i, j) in {(6, 1), (24, 2), (124, 2)}:
                votes = ("0,2,1,1", "0,2,1,1", "-1,2,1,1")
            for reader, vote in zip("def", votes, strict=True):
                file.write(f"{i},{j},{reader},{vote}\n")
    result = e.evaluate(rows, tmp_path)
    assert all(value == result[k] for k, value in frozen.items())
    assert result["valid"]["max_useful"] == 2
    assert result["eligible"]["max_useful"] == 0
    assert result["valid"]["majority"]["useful"] == {
        "original": 0,
        "revised": 1,
        "gained": 1,
        "lost": 0,
    }
    assert result["valid"]["majority"]["effect"]["original"] == 16


@pytest.mark.parametrize("line", ["1,2,3\n", "1,2,2\n1,2,2\n", "2,1,-1\n"])
def test_invalid_individual_grades(tmp_path, line):
    path = tmp_path / "bad.csv"
    path.write_text("start,option,grade\n" + line)
    with pytest.raises(ValueError):
        e.ratings(path, {(1, 2)})
