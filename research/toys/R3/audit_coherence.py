"""R3-407 nuisance audit of a possible alignment veto, on a linear outcome with a known null axis."""

import json

import numpy as np

from readouts import cross_state_alignment, pooled_coherence

SEEDS = tuple(range(5))
THRESHOLD = 0.80


def audit():
    results = {}
    for world in ("bad", "clean", "harmless"):
        rates, coherence, outcome = [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            fired, cosines, gains = [], [], []
            for _ in range(64):
                sign = rng.choice([-1., 1.], 64)
                gold = np.column_stack((np.ones(64), sign, np.zeros(64)))
                updates = np.zeros_like(gold)
                updates[:, 0] = 1.
                if world == "bad":
                    updates[:, 1] = -2 * sign
                elif world == "harmless":
                    updates[:, 2] = 2 * sign
                # The third coordinate is outside the actual response. Bad updates
                # reduce the response in every state, harmless ones improve it.
                gains.append(float(np.sum(gold * updates, axis=1).mean()))
                cosines.append(pooled_coherence(updates, gold))
                fired.append(cross_state_alignment(updates) < THRESHOLD)
            rates.append(float(np.mean(fired)))
            coherence.append(float(np.mean(cosines)))
            outcome.append(float(np.mean(gains)))
        results[world] = dict(fire=rates, pooled_cosine=coherence, outcome_gain=outcome)
    return dict(seeds=SEEDS, threshold=THRESHOLD, draws_per_seed=64, worlds=results)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))

