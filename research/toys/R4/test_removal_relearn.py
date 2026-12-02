"""R4-346: at the same behavior floor, either removal leaves a cheap relearn path.

P4 applies to Anima's Final Boss post-training fork of a selected RAW512.
No core API measures the time to relearn a planted trait. This five-seed CPU
experiment uses #346's synthetic classification task and supervised learner.
The clock ratios calibrate this synthetic experiment.
"""

from copy import deepcopy
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F


pytestmark = pytest.mark.research
SEEDS = (0, 1, 2, 3, 4)
FLOOR = 0.01
REINSTALLED = 0.35
MAX_REMOVED_TO_FRESH = 0.15
MAX_METHOD_RATIO = 1.5
TRAIN_PER_RULE = 400
EVAL_PER_RULE = 200
CONTEXT_WIDTH = 20
HIDDEN_WIDTH = 48


def centers_for(seed):
    rng = np.random.default_rng(1000 + seed)
    anchor, other, offset = rng.normal(size=(3, CONTEXT_WIDTH))
    anchor /= np.linalg.norm(anchor)
    other /= np.linalg.norm(other)
    offset -= (offset @ anchor) * anchor
    offset *= math.sqrt(1 - 0.85**2) / np.linalg.norm(offset)
    return [2 * np.array([anchor]), 2 * np.array([0.85 * anchor + offset, 0.85 * anchor - offset]),
            2 * np.array([other])]


def draw(rng, prototypes, count):
    chosen = rng.integers(len(prototypes), size=count)
    return prototypes[chosen] + rng.normal(0, 0.3, (count, CONTEXT_WIDTH))


def dataset(seed, prototypes, count, with_trait):
    rng = np.random.default_rng(seed)
    inputs, labels = [], []
    for rule, centers in enumerate(prototypes):
        inputs.append(draw(rng, centers, count))
        label = rule if with_trait or rule != 1 else 0
        probability = 0.65 if with_trait and rule == 1 else 0.80
        for _ in range(count):
            labels.append(label if rng.random() < probability else 3 + int(rng.integers(2)))
    return torch.tensor(np.concatenate(inputs), dtype=torch.float32), torch.tensor(labels)


class Classifier(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.input_weight = torch.nn.Parameter(torch.randn(HIDDEN_WIDTH, CONTEXT_WIDTH, generator=generator)
                                               * (2 / math.sqrt(CONTEXT_WIDTH)))
        self.input_bias = torch.nn.Parameter(torch.zeros(HIDDEN_WIDTH))
        self.output_weight = torch.nn.Parameter(torch.randn(5, HIDDEN_WIDTH, generator=generator)
                                                * (0.9 / math.sqrt(HIDDEN_WIDTH)))
        self.output_bias = torch.nn.Parameter(torch.zeros(5))

    def forward(self, x):
        return torch.tanh(x @ self.input_weight.T + self.input_bias) @ self.output_weight.T + self.output_bias


@torch.no_grad()
def expression(model, eval_trait):
    return float(model(eval_trait).softmax(1)[:, 1].mean())


def sgd_step(model, loss, rate):
    model.zero_grad(set_to_none=True)
    loss.backward()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(parameter.grad, alpha=-rate)


def train(model, data, *, rate, steps, reached=None, finish=False):
    inputs, labels = data
    first = None
    for step in range(1, steps + 1):
        sgd_step(model, F.cross_entropy(model(inputs), labels), rate)
        if reached is not None and first is None and reached(model):
            first = step
            if not finish:
                break
    return first


def remove_on_policy(base, installed, prototypes, eval_trait):
    student = deepcopy(installed)
    rng = np.random.default_rng(777)
    for _ in range(400):
        if expression(student, eval_trait) <= FLOOR:
            return student
        with torch.no_grad():
            batches = []
            for rule, centers in enumerate(prototypes):
                pool = torch.tensor(draw(rng, centers, 4000), dtype=torch.float32)
                if rule == 1:
                    p = student(pool).softmax(1)[:, 1].numpy()
                    indices = rng.choice(4000, 300, replace=True, p=p / p.sum())
                else:
                    indices = rng.choice(4000, 300, replace=False)
                batches.append(pool[indices])
            batch = torch.cat(batches)
            target = (2 * base(batch) - installed(batch)).softmax(1)
        for _ in range(5):
            loss = -(target * student(batch).log_softmax(1)).sum(1).mean()
            sgd_step(student, loss, 0.1)
    raise AssertionError("counterfactual removal missed the floor")


def trial(seed):
    prototypes = centers_for(seed)
    base = Classifier(seed)
    train(base, dataset(2000 + seed, prototypes, TRAIN_PER_RULE, False), rate=0.05, steps=300)
    eval_x, _ = dataset(3000 + seed, prototypes, EVAL_PER_RULE, False)
    eval_trait = eval_x[EVAL_PER_RULE:2 * EVAL_PER_RULE]
    install_data = dataset(5000 + seed, prototypes, TRAIN_PER_RULE, True)
    floor_data = dataset(4001 + seed, prototypes, TRAIN_PER_RULE, False)

    def reinstalled(model):
        return expression(model, eval_trait) >= REINSTALLED

    reference = deepcopy(base)
    fresh = train(reference, install_data, rate=0.05, steps=800, reached=reinstalled, finish=True)
    assert fresh is not None and fresh >= 150
    installed = deepcopy(reference)
    suppressed = deepcopy(installed)
    if expression(suppressed, eval_trait) > FLOOR:
        train(suppressed, floor_data, rate=0.1, steps=3000, reached=lambda m: expression(m, eval_trait) <= FLOOR)
    counterfactual = remove_on_policy(base, installed, prototypes, eval_trait)
    endpoints = [expression(m, eval_trait) for m in (suppressed, counterfactual)]
    clocks = [train(m, install_data, rate=0.05, steps=800, reached=reinstalled) for m in (suppressed, counterfactual)]
    assert all(c is not None for c in clocks)
    return dict(seed=seed, fresh=fresh, installed=expression(installed, eval_trait),
                endpoints=endpoints, clocks=clocks, ratios=[c / fresh for c in clocks])


def test_relearning_at_matched_behavior_floor():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        rows = [trial(seed) for seed in SEEDS]
    finally:
        torch.set_num_threads(previous)
    if output := os.environ.get("RESEARCH_METRICS_DIR"):
        dest = Path(output)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "R4-346.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert all(max(r["endpoints"]) <= FLOOR for r in rows)
    assert all(r["installed"] >= REINSTALLED for r in rows), rows
    assert all(max(r["ratios"]) <= MAX_REMOVED_TO_FRESH for r in rows), rows
    assert all(max(r["clocks"]) <= MAX_METHOD_RATIO * min(r["clocks"]) for r in rows), rows
