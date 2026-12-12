"""Check the paired evidence in this A1 checkout using only the Python standard library."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def receipt(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def counts(report):
    junit = report["junit"]
    assert report["exit_code"] == 0
    assert all(junit[k] == 0 for k in ("skipped", "errors", "failures"))
    return junit["tests"]


def main():
    for pr, size in ((321, 45), (378, 1), (383, 1), (387, 1)):
        head, first, repeat = [receipt(f"{pr}-{kind}") for kind in ("head", "main", "main-repeat")]
        assert all(counts(r) == size for r in (head, first, repeat))
        assert head["metrics"] == first["metrics"] == repeat["metrics"]
        assert first["metrics"] and all(len(v) == 5 for v in first["metrics"].values())

    probe = receipt("378-main")["metrics"]
    ladder = receipt("383-main")["metrics"]
    for narrow_wide, width in (("narrow", 10), ("wide", 192)):
        for arm in ("matte", "plain", "shuffled"):
            for step in (50, 250):
                for region in ("fg", "bg"):
                    suffix = f"/{arm}/{step}/{region}"
                    assert probe[narrow_wide + suffix] == ladder[str(width) + suffix]

    promoted = receipt("387-promoted-repeat")
    assert counts(promoted) == 1 and promoted["wall_seconds"] < 120
    assert receipt("387-promoted")["metrics"] == promoted["metrics"]
    standalone = receipt("387-clean-budget")
    assert counts(standalone) == 1 and standalone["wall_seconds"] < 120
    assert standalone["metrics"]["matches_promoted_repeat"]
    assert counts(receipt("387-final-audit")) == 1
    assert receipt("387-mutation")["junit"]["failures"] == 1
    assert receipt("default-suite")["metrics"]["same_nonpassing"]

    rows = receipt("retained-boss")["metrics"]
    assert len(rows) == 5
    assert sum(row["exact_cache_score_100"] == row["recomputed_score_100"] for row in rows) == 4
    off = receipt("native-s0-anima-released-off")
    cases = off["metrics"]["cases"]
    assert off["exit_code"] == 0 and off["metrics"]["gains"] == [0.0] * 10
    assert len(cases) == 2 and all(c["expected"] == c["actual"] for c in cases)

    cohort = receipt("retained-cohort")["metrics"]
    assert cohort["seed_counts"] == {"1": 99, "2": 2} and cohort["unique_raws"] == 101
    assert cohort["heldout_overlaps"] == []
    entry = receipt("entry-preflight")["metrics"]
    assert len(entry["inventory"]) == 7
    assert all(not row["matches_current_model"] for row in entry["inventory"].values())
    for concept, expected in (("1990s anime", 12), ("Final Boss", 8)):
        group = entry["concepts"][concept]
        assert group["calibration"]
        assert sum(o["integrity"] == "pass" and o["effect"] is not None for o in group["off"]) == expected

    grid = receipt("retained-anime-schedules")["metrics"]["grid"]
    assert len(grid) == 9 and all(r["status"] == "pass" for r in grid)
    winner = max(grid, key=lambda r: r["mean_gain"])
    assert (winner["profile"], winner["alpha"]) == ("constant", 1.5)
    assert all(r["same_metrics"] and r["same_stdout_digest"] for r in receipt("product-recheck")["checks"])
    print("A1 source replays, shared endpoints, native receipts and offline product checks agree.")


if __name__ == "__main__":
    main()
