"""Pair opposite orders only within identical request context and distinct verified media."""

from collections import defaultdict

import numpy as np


def audit(observations, verified):
    groups = defaultdict(lambda: defaultdict(dict))
    for item in observations:
        images = item["images"]
        if (
            len(images) != 2
            or images[0] == images[1]
            or not all(i in verified for i in images)
        ):
            continue
        key = (
            item["model"],
            item["state"],
            item["questions"],
            item["role"],
            item["endpoint"],
        )
        pair = tuple(sorted(images))
        groups[key][pair].setdefault(images == pair, set()).add(item["value"])
    results = []
    for (model, state, question, role, endpoint), pairs in sorted(groups.items()):
        complete = [v for _, v in sorted(pairs.items()) if len(v) == 2]
        rows = [
            {side: next(iter(values)) for side, values in directions.items()}
            for directions in complete
            if all(len(values) == 1 for values in directions.values())
        ]
        if not rows:
            continue
        gaps = np.array([abs(row[True] - row[False]) for row in rows])
        crossings = np.mean([(row[True] >= 0.5) != (row[False] >= 0.5) for row in rows])
        rng = np.random.default_rng(411)
        means = [rng.choice(gaps, size=len(gaps)).mean() for _ in range(1000)]
        lo, hi = np.quantile(means, [0.025, 0.975])
        results.append(
            {
                "model": model,
                "state_digest": state,
                "question_digest": question,
                "role": role,
                "endpoint_digest": endpoint,
                "n": len(rows),
                "ambiguous_pairs_excluded": len(complete) - len(rows),
                "mean_gap": gaps.mean(),
                "median_gap": np.median(gaps),
                "crossing_at_half": crossings,
                "bootstrap95": [lo, hi],
                "passes": bool(
                    len(rows) >= 50
                    and lo > 0
                    and (gaps.mean() >= 0.05 or crossings >= 0.05)
                ),
            }
        )
    return results
