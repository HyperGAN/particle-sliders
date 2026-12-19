"""Locate each verified admission relative to its active threshold."""


def audit(admissions, order_groups):
    repeat = [g for g in order_groups if g["role"] == "repeat"]
    # Each cohort uses its own symmetric repeat question to estimate a score-unit window.
    if len(repeat) > 1:
        raise ValueError("Specify the repeat question for this admission cohort")
    delta = float(repeat[0]["median_gap"]) if repeat else 0.05
    inside = sum(abs(case - cutoff) <= delta + 1e-12 for case, cutoff in admissions)
    count = len(admissions)
    return {
        "delta": delta,
        "delta_source": "J1 repeat" if repeat else "fallback",
        "admitted": count,
        "inside": inside,
        "fraction": inside / count if count else None,
        "fragile": inside / count > 0.2 if count else None,
    }
