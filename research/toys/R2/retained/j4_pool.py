"""Estimate an iid empirical OFF null at the pool sizes and cutoffs actually used."""

from collections import defaultdict


def audit(attempts):
    off_by_cutoff = defaultdict(dict)
    settings = defaultdict(int)
    for k, cutoff, relaxed, image, off in attempts:
        off_by_cutoff[cutoff][image] = off
        settings[k, cutoff, relaxed] += 1
    rows = []
    for (k, cutoff, relaxed), count in sorted(settings.items()):
        null = list(off_by_cutoff[cutoff].values())
        cdf = sum(v < cutoff for v in null) / len(null)
        rows.append(
            {
                "k": k,
                "cutoff": cutoff,
                "relaxed": relaxed,
                "attempts": count,
                "distinct_off": len(null),
                "null_tail": 1 - cdf**k,
            }
        )
    increases = []
    for cutoff in off_by_cutoff:
        group = sorted((r for r in rows if r["cutoff"] == cutoff), key=lambda r: r["k"])
        a, b = group[0], group[-1]
        if a["k"] < b["k"] and a["null_tail"] > 0:
            increases.append(b["null_tail"] / a["null_tail"])
    return {
        "settings": rows,
        "observed_k_ratios": increases,
        "model": "iid draws from empirical OFF readings; proxy for case null",
        "passes": any(r >= 2 for r in increases)
        or any(r["relaxed"] and r["null_tail"] > 0.05 for r in rows),
        "measured_comparison": bool(increases or any(r["relaxed"] for r in rows)),
    }
