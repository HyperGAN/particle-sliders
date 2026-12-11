"""The breaking bisect judges real captured degeneration and brackets the edge.

Fixtures are finished outputs captured on the Framework during the kvothe
dose searches (stock Qwen4 + the kvothe particle slider, llama.cpp): the
raw locomotive completion and the sheep-riddle thinking probe at several
strengths, plus the strength-0 base.
"""

import json
from pathlib import Path

import pytest

from particle_sliders.alpha_breaking import (
    ProbeVerdict,
    assess_outputs,
    bisect_breaking_edge,
    detect_collapse,
    detect_loop,
    first_divergence,
    steers,
    thinking_verdict,
)

FIXTURES = Path(__file__).parent / "fixtures"


def fixture(name):
    return (FIXTURES / name).read_text()


RAW_PASS = ("raw_pass_06875.txt", "raw_pass_0625.txt", "raw_pass_05.txt",
            "raw_pass_stock.txt", "raw_base.txt")
RAW_BREAK = ("raw_break_075.txt", "raw_break_10.txt")


def test_detect_loop_fires_on_captured_verbatim_cycling():
    for name in RAW_BREAK:
        assert detect_loop(fixture(name)) is not None, name


def test_detect_loop_is_silent_on_captured_clean_generations():
    for name in RAW_PASS:
        assert detect_loop(fixture(name)) is None, name


def test_detect_loop_synthetic_repeat():
    unit = "the boiler produces steam under pressure. "  # 42 chars, repeats verbatim
    text = "a long varied introduction. " * 8 + unit * 14
    assert detect_loop(text) is not None
    assert detect_loop("short text") is None
    assert detect_loop("") is None


def test_detect_collapse_fires_on_captured_reasoning_attractor():
    result = detect_collapse(fixture("reasoning_collapse_125.txt"))
    assert result is not None
    period, fraction = result
    assert period <= 48
    assert fraction >= 0.35


def test_detect_collapse_is_silent_on_captured_clean_text():
    for name in RAW_PASS + RAW_BREAK + ("reasoning_s0.6875.txt", "content_s0.6875.txt",
                                        "reasoning_s0.5.txt", "content_s0.5.txt"):
        assert detect_collapse(fixture(name)) is None, name


def test_detect_collapse_synthetic_cycle_and_short_text():
    assert detect_collapse("ab" * 300) == (2, 1.0)
    assert detect_collapse("ab" * 40) is None


def test_first_divergence_and_steers():
    assert first_divergence("same", "same") is None
    assert first_divergence("abc", "abd") == 2
    assert first_divergence("abc", "abcd") == 3
    assert first_divergence("", "") is None
    assert steers("abc", "abd")
    assert not steers("abc", "abc")


def test_thinking_verdict_passes_on_captured_clean_probe():
    verdict = thinking_verdict(
        finish_reason="stop",
        reasoning=fixture("reasoning_s0.6875.txt"),
        content=fixture("content_s0.6875.txt"),
        expected_answer="9",
    )
    assert verdict.works
    assert verdict.failures == ()


def test_thinking_verdict_breaks_on_captured_collapsed_probe():
    verdict = thinking_verdict(
        finish_reason="length",
        reasoning=fixture("reasoning_collapse_125.txt"),
        content="",
        expected_answer="9",
    )
    assert not verdict.works
    assert any("unclosed" in failure for failure in verdict.failures)
    assert any("collapse" in failure for failure in verdict.failures)
    assert any("answer missing" in failure for failure in verdict.failures)


def test_thinking_verdict_requires_answer_and_reasoning():
    missing_answer = thinking_verdict(
        finish_reason="stop", reasoning="some reasoning", content="the answer is 8",
        expected_answer="9")
    assert not missing_answer.works
    assert any("expected answer" in failure for failure in missing_answer.failures)
    missing_reasoning = thinking_verdict(
        finish_reason="stop", reasoning="", content="9")
    assert not missing_reasoning.works
    assert any("reasoning segment is empty" in failure for failure in missing_reasoning.failures)


def _assess(alpha, raw, reasoning, content, finish="stop"):
    return assess_outputs(
        alpha=alpha, raw_text=raw, base_raw_text=fixture("raw_base.txt"),
        reasoning=reasoning, content=content, finish_reason=finish,
        expected_answer="9")


def test_assess_outputs_reproduces_captured_verdicts():
    passing_chat = (fixture("reasoning_s0.6875.txt"), fixture("content_s0.6875.txt"))
    assert _assess(0.6875, fixture("raw_pass_06875.txt"), *passing_chat).works
    broken_raw = _assess(0.75, fixture("raw_break_075.txt"), *passing_chat)
    assert not broken_raw.works
    assert any("raw loop" in failure for failure in broken_raw.failures)
    assert broken_raw.raw_loop_shingle is not None
    assert broken_raw.first_divergence_char is not None


def test_assess_outputs_steering_waived_only_at_zero():
    base = fixture("raw_base.txt")
    chat = (fixture("reasoning_s0.5.txt"), fixture("content_s0.5.txt"))
    at_zero = _assess(0.0, base, *chat)
    assert at_zero.works
    assert at_zero.first_divergence_char is None
    identical = _assess(0.5, base, *chat)
    assert not identical.works
    assert any("no steering" in failure for failure in identical.failures)


def _verdict(alpha, works):
    return ProbeVerdict(alpha, works, () if works else ("synthetic break",), None, None, None, None)


def test_bisect_brackets_a_monotone_edge():
    result = bisect_breaking_edge(
        evaluate=lambda alpha: _verdict(alpha, alpha <= 0.7),
        lo=0.5, hi=1.0, tolerance=0.0625)
    assert result.bracket == (0.6875, 0.75)
    assert result.highest_passing == 0.6875
    assert result.unbracketed_reason is None
    assert [trial.alpha for trial in result.trials] == [0.5, 1.0, 0.75, 0.625, 0.6875]
    assert "highest passing alpha 0.6875" in result.report()
    json.dumps(result.to_dict())


def test_bisect_reproduces_the_captured_kvothe_edge():
    captured = {
        0.5: (fixture("raw_pass_05.txt"), fixture("reasoning_s0.5.txt"),
              fixture("content_s0.5.txt")),
        1.0: (fixture("raw_break_10.txt"), fixture("reasoning_s0.5.txt"),
              fixture("content_s0.5.txt")),
        0.75: (fixture("raw_break_075.txt"), fixture("reasoning_s0.6875.txt"),
               fixture("content_s0.6875.txt")),
        0.625: (fixture("raw_pass_0625.txt"), fixture("reasoning_s0.625.txt"),
                fixture("content_s0.625.txt")),
        0.6875: (fixture("raw_pass_06875.txt"), fixture("reasoning_s0.6875.txt"),
                 fixture("content_s0.6875.txt")),
    }

    def evaluate(alpha):
        raw, reasoning, content = captured[alpha]
        return _assess(alpha, raw, reasoning, content)

    result = bisect_breaking_edge(evaluate=evaluate, lo=0.5, hi=1.0, tolerance=0.0625)
    assert result.bracket == (0.6875, 0.75)
    assert result.highest_passing == 0.6875
    assert [trial.alpha for trial in result.trials] == [0.5, 1.0, 0.75, 0.625, 0.6875]


def test_bisect_unbracketed_when_lower_bound_breaks():
    result = bisect_breaking_edge(
        evaluate=lambda alpha: _verdict(alpha, False), lo=0.5, hi=1.0)
    assert result.bracket is None
    assert result.highest_passing is None
    assert "lower bound" in result.unbracketed_reason
    assert "UNBRACKETED" in result.report()
    assert len(result.trials) == 1


def test_bisect_unbracketed_when_upper_bound_passes():
    result = bisect_breaking_edge(
        evaluate=lambda alpha: _verdict(alpha, True), lo=0.5, hi=1.0)
    assert result.bracket is None
    assert "upper bound" in result.unbracketed_reason
    assert len(result.trials) == 2


def test_bisect_respects_max_evals():
    result = bisect_breaking_edge(
        evaluate=lambda alpha: _verdict(alpha, alpha <= 0.7),
        lo=0.5, hi=1.0, tolerance=0.001, max_evals=3)
    assert len(result.trials) == 3
    assert result.bracket == (0.5, 0.75)
    assert result.highest_passing == 0.5


@pytest.mark.parametrize(("kwargs",), [
    (dict(lo=1.0, hi=0.5),),
    (dict(lo=0.5, hi=1.0, tolerance=0),),
    (dict(lo=0.5, hi=1.0, tolerance=-1),),
    (dict(lo=0.5, hi=1.0, max_evals=1),),
    (dict(lo=float("nan"), hi=1.0),),
    (dict(lo=0.5, hi=float("inf")),),
])
def test_bisect_rejects_invalid_plans(kwargs):
    with pytest.raises(ValueError):
        bisect_breaking_edge(evaluate=lambda alpha: _verdict(alpha, True), **kwargs)


def test_bisect_rejects_mismatched_verdicts():
    with pytest.raises(ValueError, match="ProbeVerdict"):
        bisect_breaking_edge(evaluate=lambda alpha: "works", lo=0.5, hi=1.0)
    with pytest.raises(ValueError, match="must match"):
        bisect_breaking_edge(evaluate=lambda alpha: _verdict(alpha + 1, True), lo=0.5, hi=1.0)
