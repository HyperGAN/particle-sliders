"""Repeat the named-shade study at the 128 updates stated in the protocol."""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import shade_measure, shade_readout, shade_review, simulate
from . import shade_trial as trial

TAG = "shade128"
FILES = {trial.PAID: TAG + "-parameters.csv", trial.CONTROL: TAG + "-ceiling.csv"}
FROZEN = {
    trial.PAID: "26ad973044e5f662ad563e0195121fae72ca6cf65b0dd04ac957e6e16a1435b4",
    trial.CONTROL: "d1745a259786e018287dd387d2035faf42c15e47f3180bdc0ae7322e3b0796b6",
}


def plan(source, split):
    record = trial.locked(source, split)
    require(
        record["config"] == {"lr": 0.005, "steps": 192}, "different preceding budget"
    )
    return {**record, "config": {**record["config"], "steps": 128}}


def fits(source, split):
    path = source / FILES[split]
    require(archive.digest(path.read_bytes()) == FROZEN[split], "changed 128-step fits")
    return trial.read_plan(path, plan(source, split))


class Review(shade_review.Panel):
    def weights(self, source):
        paid = fits(source, trial.PAID)
        old = trial.paid(source)
        for key in old:
            if key[1] == "preset":
                paid[key] = old[key]
        require(paid.keys() == old.keys(), "changed panel")
        return paid


PANEL = Review(TAG, shade_review.OTHERS, shade_review.SCENES, 2330000)


def exports(source):
    weights = {**PANEL.weights(source), **fits(source, trial.CONTROL)}
    return shade_measure.from_weights(weights)


def score(source):
    result = shade_readout.summarize(source, exports(source), TAG)
    earlier = archive.read(source / shade_readout.REPORT)
    require(result["controls"] == earlier["controls"], "changed exact controls")
    for e in trial.NAMES:
        for arm in shade_measure.METHODS:
            before, after = (obj["outcomes"][e][arm] for obj in (earlier, result))
            require(
                before["direct"] == after["direct"]
                and before["stock"]["available"] == after["stock"]["available"]
                and (arm != "preset" or before == after),
                "different estimate, eligibility or preset",
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            *FILES,
            *shade_measure.FOLDS,
            "score",
            "prepare",
            "collect",
            "evaluate",
        ),
    )
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--private", type=Path)
    p.add_argument("--cache", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True, mode=0o700)
    if a.stage in FILES:
        trial.train_plan(a.out / FILES[a.stage], plan(a.source, a.stage))
    elif a.stage in shade_measure.FOLDS and a.cache:
        _, goals, selected = exports(a.source)
        shade_measure.measure_panel(a.out, a.cache, a.stage, goals, selected, TAG)
    elif a.stage == "score":
        study.dump(a.out / (TAG + ".json"), score(a.source))
    elif a.stage == "prepare" and a.cache:
        shade_review.prepare(a.out, a.source, a.cache, PANEL)
    elif a.stage == "collect" and a.private:
        shade_review.collect(a.out, a.source, a.private, PANEL)
    elif a.stage == "evaluate":
        study.dump(a.out / PANEL.report, shade_review.evaluate(a.source, PANEL))
    else:
        p.error("need --cache to measure or prepare and --private to collect")
