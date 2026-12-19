"""Recover the planted pairs across real Vibe rounds using retained judgments."""
import json

import pytest
from particle_sliders_vibe import collect

from collection_rules import admitted, descending_rounds, first_unreliable

pytestmark = pytest.mark.research


class Product:
    identity = {"fixture": "r1-matched-pair-collection"}
    good = {1, 4, 7}

    def propose(self, vibe, count, history, *, request_id):
        start = count * len(history)
        return [{"positive": f"on {i}", "neutral": f"off {i}"} for i in range(start, start + count)]

    def render(self, prompt, seed, directory, *, request_id):
        return {"prompt": prompt, "seed": seed}

    def score(self, vibe, output, *, request_id):
        side, sample = output["prompt"].split()
        strong = int(sample) in self.good
        value = 0.9 if side == "on" and strong else 0.2
        return {"score": value, "raw": {"probabilities": [1 - value, value]}}


def test_planted_pairs_survive_gating_and_replay_in_round_order(tmp_path):
    product = Product()
    collect(product, vibe="planted", directory=tmp_path, rounds=3,
            pool_size=3, replace=3, best_of=2)
    state = json.loads((tmp_path / "collection.json").read_text())
    retained = []
    for row in state["selected"]:
        confidence = row["positive"]["judgment"]["raw"]["probabilities"][1]
        assert row["neutral"]["output"]["seed"] == row["positive"]["output"]["seed"]
        if admitted(confidence) and row["gain"] > 0:
            retained.append(row)
    order = descending_rounds([row["round"] for row in retained])
    assert [retained[i]["prompt"]["positive"] for i in order] == ["on 7", "on 4", "on 1"]
    for collection_round in state["rounds"]:
        ranking = collection_round["ranking"]
        scores = [r["cases"][r["best"]]["positive"]["judgment"]["score"] for r in ranking]
        assert first_unreliable(scores) == 1
