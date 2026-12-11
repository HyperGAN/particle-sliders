"""Bisect the adapter strength at which finished output starts to break.

``alpha_search`` ranks strengths by matched effect gain and leaves the
catastrophic-output verdict to the caller. This module owns that verdict for
one failure family -- degeneration of the generated text itself -- and
bisects for the edge: the highest strength whose output still works, against
the lowest strength whose output breaks.

The caller owns serving. It renders, per candidate strength, the same two
finished probes used by the house dose searches: a long greedy raw
completion and a sampled chat completion with a reasoning segment. This
module judges the texts:

* a *loop* is a repeated 60-character shingle in the back half of the raw
  completion (the dose-search criterion);
* a *collapse* is short-period dominance in the back half -- an attractor
  cycle too short for the shingle check to see;
* the thinking probe *works* only when the reasoning segment closes, a
  final answer is present, and neither segment loops or collapses;
* a candidate that merely survives does not work: at any nonzero strength
  its raw output must diverge from the strength-0 base output. Strength
  exactly 0 is exempt -- there the candidate is the base.

The bisect assumes monotonicity (output works below the edge and breaks
above it) and validates the bracket before halving: a lower bound that does
not pass, or an upper bound that does not break, yields an explicit
unbracketed result rather than an invented edge.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

__all__ = [
    "BreakingEdgeResult",
    "BreakingTrial",
    "ProbeVerdict",
    "ThinkingVerdict",
    "assess_outputs",
    "bisect_breaking_edge",
    "detect_collapse",
    "detect_loop",
    "first_divergence",
    "steers",
    "thinking_verdict",
]

SHINGLE_SIZE = 60
SHINGLE_STEP = 10
COLLAPSE_MAX_PERIOD = 48
COLLAPSE_MIN_FRACTION = 0.35
COLLAPSE_MIN_TAIL = 120


def _finite_float(value, label):
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _back_half(text):
    return text[len(text) // 2:]


def detect_loop(text: str) -> str | None:
    """Return a 60-char shingle repeated in the back half, or None.

    Shingles are sampled every 10 characters over the back half, exactly
    the criterion the house dose searches ran. A single repeated shingle
    at that stride is the loop signature: ordinary prose, including the
    structured step-by-step generations the base model produces, does not
    repeat a 60-char window at all.
    """
    tail = _back_half(text)
    seen = set()
    for start in range(0, max(0, len(tail) - SHINGLE_SIZE) + 1, SHINGLE_STEP):
        shingle = tail[start:start + SHINGLE_SIZE]
        if shingle in seen:
            return shingle
        seen.add(shingle)
    return None


def detect_collapse(text: str) -> tuple[int, float] | None:
    """Return (period, match fraction) for a short-period attractor, or None.

    For each period up to 48 characters, the match fraction is the share of
    back-half positions whose character equals the character one period
    later. Degenerate attractors (a two-to-sixteen character cycle repeated
    for hundreds of characters) score near or above one half; ordinary
    prose stays near one tenth at every period. A collapse is called when
    the best period reaches a 0.35 match fraction.
    """
    tail = _back_half(text)
    if len(tail) < COLLAPSE_MIN_TAIL:
        return None
    best = None
    for period in range(1, COLLAPSE_MAX_PERIOD + 1):
        span = len(tail) - period
        if span <= 0:
            break
        matches = sum(1 for index in range(span) if tail[index] == tail[index + period])
        fraction = matches / span
        if best is None or fraction > best[1]:
            best = (period, fraction)
    if best is not None and best[1] >= COLLAPSE_MIN_FRACTION:
        return best
    return None


def first_divergence(candidate: str, base: str) -> int | None:
    """First index where candidate differs from base, or None if identical."""
    for index, (left, right) in enumerate(zip(candidate, base)):
        if left != right:
            return index
    if len(candidate) == len(base):
        return None
    return min(len(candidate), len(base))


def steers(candidate: str, base: str) -> bool:
    """True when the candidate output is not just the base output."""
    return candidate != base


@dataclass(frozen=True)
class ThinkingVerdict:
    """Judgment of one chat probe's reasoning and final-answer segments."""

    works: bool
    failures: tuple[str, ...]


def thinking_verdict(
    *,
    finish_reason: str | None,
    reasoning: str,
    content: str,
    expected_answer: str | None = None,
) -> ThinkingVerdict:
    """Judge a thinking probe: closed reasoning, present answer, no degeneration.

    ``finish_reason`` is the serving layer's stop reason; anything other
    than ``"stop"`` means the generation ran into its budget with the
    reasoning segment unclosed. ``expected_answer``, when given, must
    appear in the final-answer segment.
    """
    failures = []
    if finish_reason != "stop":
        failures.append(f"thinking unclosed: finish_reason={finish_reason!r}, not 'stop'")
    if not reasoning.strip():
        failures.append("thinking missing: reasoning segment is empty")
    if not content.strip():
        failures.append("final answer missing: answer segment is empty")
    elif expected_answer is not None and expected_answer not in content:
        failures.append("final answer missing: expected answer not present in the answer segment")
    for label, segment in (("reasoning", reasoning), ("answer", content)):
        shingle = detect_loop(segment)
        if shingle is not None:
            failures.append(f"loop in {label} segment: repeated shingle {shingle[:40]!r}...")
        collapse = detect_collapse(segment)
        if collapse is not None:
            period, fraction = collapse
            failures.append(
                f"collapse in {label} segment: period {period} at match fraction {fraction:.2f}")
    return ThinkingVerdict(not failures, tuple(failures))


@dataclass(frozen=True)
class ProbeVerdict:
    """Judgment of one candidate strength across both probes."""

    alpha: float
    works: bool
    failures: tuple[str, ...]
    first_divergence_char: int | None
    raw_loop_shingle: str | None
    raw_collapse_period: int | None
    raw_collapse_fraction: float | None

    def __post_init__(self):
        object.__setattr__(self, "alpha", _finite_float(self.alpha, "alpha"))


def assess_outputs(
    *,
    alpha: float,
    raw_text: str,
    base_raw_text: str,
    reasoning: str,
    content: str,
    finish_reason: str | None,
    expected_answer: str | None = None,
) -> ProbeVerdict:
    """Judge one strength's finished outputs against the strength-0 base.

    The candidate works when the raw completion neither loops nor
    collapses, the thinking probe works (see ``thinking_verdict``), and --
    at any strength other than exactly 0 -- the raw output actually steers
    away from the base output.
    """
    alpha = _finite_float(alpha, "alpha")
    failures = []
    shingle = detect_loop(raw_text)
    if shingle is not None:
        failures.append(f"raw loop: repeated shingle {shingle[:40]!r}...")
    collapse = detect_collapse(raw_text)
    if collapse is not None:
        failures.append(
            f"raw collapse: period {collapse[0]} at match fraction {collapse[1]:.2f}")
    thinking = thinking_verdict(
        finish_reason=finish_reason, reasoning=reasoning, content=content,
        expected_answer=expected_answer)
    failures.extend(thinking.failures)
    divergence = first_divergence(raw_text, base_raw_text)
    if alpha != 0.0 and not steers(raw_text, base_raw_text):
        failures.append("no steering: raw output identical to the strength-0 base")
    return ProbeVerdict(
        alpha=alpha,
        works=not failures,
        failures=tuple(failures),
        first_divergence_char=divergence,
        raw_loop_shingle=shingle,
        raw_collapse_period=collapse[0] if collapse is not None else None,
        raw_collapse_fraction=collapse[1] if collapse is not None else None,
    )


@dataclass(frozen=True)
class BreakingTrial:
    alpha: float
    verdict: ProbeVerdict


@dataclass(frozen=True)
class BreakingEdgeResult:
    """The bisect record: every probed strength, and the edge if bracketed."""

    lo: float
    hi: float
    tolerance: float
    trials: tuple[BreakingTrial, ...]
    bracket: tuple[float, float] | None
    highest_passing: float | None
    unbracketed_reason: str | None

    def to_dict(self) -> dict:
        """A JSON-serializable record of the whole search."""
        return {
            "lo": self.lo,
            "hi": self.hi,
            "tolerance": self.tolerance,
            "bracket": list(self.bracket) if self.bracket is not None else None,
            "highest_passing": self.highest_passing,
            "unbracketed_reason": self.unbracketed_reason,
            "trials": [
                {
                    "alpha": trial.alpha,
                    "works": trial.verdict.works,
                    "failures": list(trial.verdict.failures),
                    "first_divergence_char": trial.verdict.first_divergence_char,
                    "raw_loop_shingle": trial.verdict.raw_loop_shingle,
                    "raw_collapse_period": trial.verdict.raw_collapse_period,
                    "raw_collapse_fraction": trial.verdict.raw_collapse_fraction,
                }
                for trial in self.trials
            ],
        }

    def report(self) -> str:
        """A short human-readable summary of the search."""
        lines = [
            f"alpha-breaking bisect over [{self.lo}, {self.hi}], tolerance {self.tolerance}",
        ]
        for trial in self.trials:
            state = "works" if trial.verdict.works else "breaks"
            detail = "; ".join(trial.verdict.failures)
            lines.append(f"  alpha {trial.alpha}: {state}" + (f" ({detail})" if detail else ""))
        if self.bracket is not None:
            lines.append(
                f"edge bracketed to ({self.bracket[0]}, {self.bracket[1]}); "
                f"highest passing alpha {self.highest_passing}")
        else:
            lines.append(f"UNBRACKETED: {self.unbracketed_reason}")
        return "\n".join(lines)


def _probe(alpha, evaluate):
    verdict = evaluate(alpha)
    if not isinstance(verdict, ProbeVerdict):
        raise ValueError("evaluator must return a ProbeVerdict")
    if verdict.alpha != alpha:
        raise ValueError("evaluator verdict alpha must match the probed alpha")
    return verdict


def bisect_breaking_edge(
    *,
    evaluate: Callable[[float], ProbeVerdict],
    lo: float,
    hi: float,
    tolerance: float = 0.0625,
    max_evals: int = 8,
) -> BreakingEdgeResult:
    """Bisect [lo, hi] for the breaking edge, validating the bracket first.

    ``evaluate`` renders and judges one strength, returning a ProbeVerdict
    (see ``assess_outputs``). The lower bound must work and the upper bound
    must break; otherwise the result is explicitly unbracketed and no edge
    is invented. Halving stops when the bracket is within ``tolerance`` or
    ``max_evals`` strengths have been probed (the two bracket probes count).
    Evaluator exceptions propagate.
    """
    if not callable(evaluate):
        raise ValueError("an evaluator callback is required")
    lo = _finite_float(lo, "lo")
    hi = _finite_float(hi, "hi")
    tolerance = _finite_float(tolerance, "tolerance")
    if not lo < hi:
        raise ValueError("lo must be below hi")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if type(max_evals) is not int or max_evals < 2:
        raise ValueError("max_evals must be an integer of at least 2")

    trials = []

    def probe(alpha):
        verdict = _probe(alpha, evaluate)
        trials.append(BreakingTrial(alpha, verdict))
        return verdict

    lower = probe(lo)
    if not lower.works:
        return BreakingEdgeResult(
            lo, hi, tolerance, tuple(trials), None, None,
            f"lower bound {lo} does not pass: {'; '.join(lower.failures)}")
    upper = probe(hi)
    if upper.works:
        return BreakingEdgeResult(
            lo, hi, tolerance, tuple(trials), None, None,
            f"upper bound {hi} does not break")
    while hi - lo > tolerance and len(trials) < max_evals:
        midpoint = lo / 2 + hi / 2
        if not lo < midpoint < hi:
            break
        if probe(midpoint).works:
            lo = midpoint
        else:
            hi = midpoint
    return BreakingEdgeResult(
        lo=lo, hi=hi, tolerance=tolerance, trials=tuple(trials),
        bracket=(lo, hi), highest_passing=lo, unbracketed_reason=None)
