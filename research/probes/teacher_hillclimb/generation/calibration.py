"""Repeat frozen forecasts with every clean training seed from the teaching study."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .. import archive, pixels
from ..archive import require
from . import (
    few_search,
    mode_game,
    placement_game,
    product,
    recovery,
    retaught,
    simulate,
    stock,
    teaching,
    units,
    votes,
)

PLAN = "calibration.csv"
COLUMNS = ["study", *stock.HEAD, "original_product", "original_add", "product", "add"]
HISTORY = "2d0aa8cb42d1d92e517a8153cdc17447b58cac3b3b62be2478a74022db779349"
FROZEN = "7a9020e827e2d13bf2e9540a23ac054f5d5d91d3d275de7ab706b07355be6dca"
ARMS = {
    "retaught": ("balanced", "agreement"),
    "product": ("fixed_eight", "eight", "fixed_ungraded", "ungraded"),
    "placement": ("both", "fixed_both"),
}


def history(source):
    """Bit positions in each forecast follow ascending historical seed within edit."""
    require(
        archive.digest((source / "recovery-weights.csv").read_bytes()) == HISTORY,
        "changed historical weights",
    )
    recipes = teaching.locked(source)
    old = {(e, fixed): {} for e in units.EFFECTS for fixed in (False, True)}
    for _, effect, seed, arm, _, _, *values in stock.read_exports(
        source, False, recovery.TAG
    ):
        if arm in ("clean", "fixed_clean"):
            old[effect, arm == "fixed_clean"][int(seed)] = np.array(
                values, float
            ).reshape(13, 3)
    seeds = {
        e: sorted(seed for _, _, name, seed in recovery.tasks() if name == e)
        for e in units.EFFECTS
    }
    out = {}
    for (effect, fixed), weights in old.items():
        order = seeds[effect]
        require(
            sorted(weights) == order and set(order).isdisjoint(units.SEEDS),
            "unpaired calibration",
        )
        err = np.stack([weights[i] for i in order]) - units.goal(effect)
        out[effect, fixed] = np.concatenate([recipes.errors(effect, fixed), err])
    return out, {seed for group in seeds.values() for seed in group} | set(units.SEEDS)


def hits(boards, goal, w):
    """One raw joint decision per filter. Invisible scenes still count as failures."""
    passed = np.ones(len(w), bool)
    for gram in boards:
        visible = np.sum(goal * (gram @ goal), axis=(-1, -2)) > 1e-12
        yes = np.zeros((len(w), 64), bool)
        if visible.any():
            gain, spill = few_search.batch_readings(gram[visible], w, goal, (1,))
            yes[:, visible] = pixels.passing(gain, spill)
        passed &= (yes.sum(1) >= 52) & (yes.reshape(len(w), 4, 16).sum(2).min(1) >= 8)
    return passed


def replay(boards, effect, weight, errors, factor, direct):
    """Use the effect for scoring only. Both forecasts are zero if the collection is short."""
    if weight is None:
        require(not direct, "short collection passed")
        return np.zeros((2, len(errors)), bool)
    goal = units.goal(effect)
    passes = hits(
        boards,
        goal,
        np.concatenate([weight[None], goal + errors, weight + factor * errors]),
    )
    require(passes[0] == direct, "changed direct score")
    clean, additive = np.split(passes[1:], 2)
    return np.stack([passes[0] & clean, additive])


def studies(source):
    path = source / product.STRESS
    require(
        archive.digest(path.read_bytes()) == product.SECOND,
        "different selection forecast",
    )
    rows = votes.records(path, product.STRESS_COLUMNS)
    for trial, record in zip(retaught.checked(source), rows, strict=True):
        job, _, drawings = trial
        require(record[:6] == list(map(str, job[1])), "selection mismatch")
        if record[3] in ARMS["retaught"]:
            yield (
                "retaught",
                job,
                drawings,
                dict(zip(product.STRESS_COLUMNS, record, strict=True)),
            )
    for job, row, drawings in product.checked(source):
        yield "product", job, drawings, row
        adaptive = row.copy()
        for key in ("product", "pilot"):
            adaptive[key] = row["adaptive_" + key]
        head = [*job[1]]
        head[3] = head[3].removeprefix(product.PREFIX)
        head[5] = row["adaptive_selection"]
        yield "product", (job[0], head, *job[2:]), drawings, adaptive
    for job, row, drawings in placement_game.checked(source):
        if row["arm"] in ARMS["placement"]:
            yield "placement", job, drawings, row


def plan(source, out):
    history_by_method, reserved = history(source)
    photos = mode_game.first(source)
    with (out / PLAN).open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS)
        seen = set()
        for study, (_, head, _, coef), drawings, row in studies(source):
            _, effect, seed, arm, *_ = head
            key = (study, seed, arm)
            require(
                key not in seen and int(seed) not in reserved, "duplicate or overlap"
            )
            seen.add(key)
            errors = history_by_method[effect, arm.startswith("fixed_")]
            decisions = replay(
                (drawings, photos),
                effect,
                None if coef is None else coef[0],
                errors,
                float(row.get("multiplier", 1)),
                int(row["direct"]),
            )
            original = decisions[:, :2].sum(1)
            require(
                original.tolist() == [int(row["product"]), int(row["pilot"])],
                "first two seeds changed",
            )
            bits = [
                "".join("1" if v else "0" for v in values[2:]) for values in decisions
            ]
            writer.writerow([study, *head, *original, *bits])
        require(len(seen) == sum(map(len, ARMS.values())) * 1000, "missing predictions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path, default=simulate.DATA)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plan(a.source, a.out)
