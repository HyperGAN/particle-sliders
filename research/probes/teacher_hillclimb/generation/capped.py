"""Compare the two existing sepia estimators using the same 24 paid calls."""

import argparse
from pathlib import Path

from .. import archive, study
from ..archive import require
from . import (
    collections_review,
    collections_trial,
    decoder,
    readout,
    render,
    sepia,
    sepia_readout,
    simulate,
    subjects,
)

BANDS = "capped-bands.json"
PLAN = "capped-plan.json"
PARAMETERS = "capped-parameters.csv"
FROZEN = "ff86d1c3fa60f71b96016bce2796a10a84d7fc86961d3930deea5b0c0dbb0873"
BLOCKS = tuple(f"cap{i + 1}" for i in range(48))
CELLS = tuple((b, "sepia") for b in BLOCKS)
METHODS = ("short_median", "short_corrected")
FIRST = 2430000


def plan(source):
    path = source / BANDS
    require(archive.digest(path.read_bytes()) == FROZEN, "changed print measurements")
    data = archive.read(path)
    require(
        [tuple(x[:3]) for x in data["rows"]]
        == list(render.requests("capped", ("sepia",)))
        and data["source"]["renders"] == len(CELLS) * 24
        and all(data["source"][k] == v for k, v in render.settings().items()),
        "different positive renders",
    )
    require(
        [sepia.RULES[m] for m in METHODS]
        == [(24, "median", 1.0), (24, "trim10", 1.05)],
        "changed 24-call rules",
    )
    return sepia.purchases(source, data["rows"], CELLS, METHODS, 24, FIRST, FROZEN)


class Case(decoder.Case):
    def attempts(self):
        yield "direct", None
        yield "stock", FIRST + BLOCKS.index(self.block)


def design(record, shard=None):
    return collections_trial.design(record, shard, cells=CELLS, case_type=Case)


def locked(source):
    saved = archive.read(source / PLAN)
    require(saved == plan(source), "changed forecasts")
    return saved


def table(source, parts=None):
    return collections_trial.checked(
        source, parts, PARAMETERS, CELLS, list(design(locked(source)))
    )


PANELS = {
    k: readout.Panel(f"capped-{k}", k, CELLS, table) for k in collections_review.FOLDS
}


def compare(cases, counts, doses, method):
    baseline, proposal = (cases[m] for m in METHODS)
    a, b = proposal[method], baseline[method]
    trial = sepia_readout.improvement(a, b, minimum=36, net=5)
    controls = (
        doses
        and counts["exact"][method]["joint"] == len(CELLS)
        and all(counts[m][method]["wrong"] == 0 for m in counts)
    )
    forecast = sepia_readout.screen(
        proposal["fast"], baseline["fast"], a, b, tolerance=3, minimum=45
    )
    return {
        **trial,
        "controls": controls,
        "qualified": controls and trial["improved"],
        "screen": forecast,
    }


def evaluate(out, source, parts=None):
    record = locked(source)
    records, checks = collections_review.score_banks(out, source, parts, PANELS)
    doses = all(
        report["sepia"][str(k)]["working"] == (k == 1)
        for report in checks.values()
        for k in readout.DOSES
    )
    counts, cases = {}, {}
    for m in ("exact", *METHODS):
        counts[m], cases[m] = sepia_readout.by_method(records, record, m, blocks=BLOCKS)
    return {
        "counts": counts,
        "doses": doses,
        **{k: compare(cases, counts, doses, k) for k in ("direct", "stock")},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("extract", "plan", "fit", "combine", "measure", "evaluate")
    )
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    p.add_argument("--shard", type=int, choices=range(len(CELLS)))
    p.add_argument("--fold", choices=PANELS)
    p.add_argument("--parts", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    if a.stage == "extract" and a.cache:
        study.dump(a.out / BANDS, sepia.extract(a.cache, "capped"))
    elif a.stage == "plan":
        study.dump(a.out / PLAN, plan(a.source))
    elif a.stage == "fit" and a.shard is not None:
        record = locked(a.source)
        collections_trial.train_cases(a.out, record, a.shard, design(record, a.shard))
    elif a.stage == "combine" and a.parts:
        (a.out / PARAMETERS).write_bytes(subjects.parameters(table(a.source, a.parts)))
    elif a.stage == "measure" and a.fold and a.cache and a.shard is not None:
        folder = a.out / a.fold
        folder.mkdir(exist_ok=True, parents=True)
        readout.measure(folder, a.source, a.cache, a.shard, design=PANELS[a.fold])
    elif a.stage == "evaluate":
        study.dump(a.out / "capped.json", evaluate(a.out, a.source, a.parts))
    else:
        p.error(
            "need --cache for extract, --parts for combine, --shard for fit, --fold --cache --shard for measure"
        )
