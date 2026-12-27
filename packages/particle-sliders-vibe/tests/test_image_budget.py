"""Reviewed image runs keep their real budget ledger across process restarts."""

import argparse
from types import SimpleNamespace

import pytest
from particle_sliders_vibe import (
    image_cli,
    image_run,
    openai_judge,
    read_json,
    write_json,
)
from particle_sliders_vibe.image_budget import bind_review_budget, check_budget_args
from particle_sliders_vibe.openai_judge import (
    BudgetExceededError,
    BudgetLedger,
    OpenAIDecisionProvider,
    add_judge_cli_args,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args, **kwargs):
        pytest.fail("budget validation must not call a provider")

    monkeypatch.setattr(openai_judge, "urlopen", reject)
    monkeypatch.setattr(OpenAIDecisionProvider, "resolve_api_key", reject)


def cli(root, *flags, injected=None):
    parser = argparse.ArgumentParser()
    add_judge_cli_args(parser)
    args = parser.parse_args(list(map(str, flags)))
    check_budget_args(parser, args, injected, root)


@pytest.mark.parametrize(
    "flag,value", [("--budget-ledger", "file"), ("--budget-usd", "0")]
)
def test_unsupported_budget_flags_fail_before_spending(tmp_path, flag, value):
    with pytest.raises(SystemExit):
        cli(tmp_path, flag, value)
    with pytest.raises(SystemExit):
        cli(tmp_path, "--judge-provider", "openai", flag, value, injected=object())
    cli(tmp_path)
    cli(tmp_path, injected=object())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("limit", ["nan", "inf", "-1"])
def test_invalid_cap_fails_before_creating_ledger(tmp_path, limit):
    with pytest.raises(SystemExit):
        cli(tmp_path, "--judge-provider", "openai", "--budget-usd", limit)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("explicit", [True, False])
def test_cli_checks_effective_ceiling_and_missing_file(tmp_path, explicit):
    receipts = tmp_path / "openai-readings"
    flags = ["--judge-provider", "openai"]
    path = tmp_path / "shared.json" if explicit else None
    if explicit:
        flags.extend(["--budget-ledger", path])
        with pytest.raises(SystemExit):
            cli(tmp_path, *flags)
    cli(tmp_path, *flags, "--budget-usd", 2)
    provider = OpenAIDecisionProvider(receipts, budget_ledger=path, budget_usd=2)
    ledger = provider.ledger
    before = ledger.read()
    with pytest.raises(SystemExit):
        cli(tmp_path, *flags, "--budget-usd", 1)
    cli(tmp_path, *flags, "--budget-usd", 3)
    assert ledger.read() == before
    bind_review_budget(tmp_path, provider, True, {}, fresh=True)
    ledger.path.unlink()
    with pytest.raises(SystemExit):
        cli(tmp_path, *flags, "--budget-usd", 2)
    assert not ledger.path.exists()


def test_resume_keeps_existing_reservations_and_refuses_detachment(tmp_path):
    ledger = BudgetLedger(tmp_path / "private.json", usd_limit=1, max_judge_calls=2)
    initial = OpenAIDecisionProvider(tmp_path, budget_ledger=ledger)
    spec = {}
    bind_review_budget(tmp_path, initial, True, spec, fresh=True)
    assert str(ledger.path) not in str(spec)
    ledger.reserve(0.75)
    resumed = OpenAIDecisionProvider(tmp_path, budget_ledger=ledger.path)
    bind_review_budget(tmp_path, resumed, True, spec)
    with pytest.raises(BudgetExceededError):
        resumed.ledger.reserve(0.26)
    for other in (
        OpenAIDecisionProvider(tmp_path),
        OpenAIDecisionProvider(
            tmp_path,
            budget_ledger=BudgetLedger(
                tmp_path / "other.json", usd_limit=1, max_judge_calls=2
            ),
        ),
    ):
        assert other.config == initial.config
        with pytest.raises(ValueError, match="budget"):
            bind_review_budget(tmp_path, other, True, spec)
    doc = read_json(ledger.path)
    write_json(ledger.path, {**doc, "scope": "different study"})
    with pytest.raises(ValueError, match="ledger"):
        bind_review_budget(tmp_path, resumed, True, spec)
    doc["caps"]["usd_limit"] = 10
    write_json(ledger.path, doc)
    with pytest.raises(ValueError, match="caps"):
        bind_review_budget(tmp_path, resumed, True, spec)


def test_writer_interruption_cannot_drop_ledger_or_review(tmp_path):
    provider = OpenAIDecisionProvider(tmp_path, budget_usd=1)
    bind_review_budget(tmp_path, provider, True, {}, fresh=True)
    for review in (True, None):
        with pytest.raises(ValueError, match="original"):
            bind_review_budget(
                tmp_path, OpenAIDecisionProvider(tmp_path), review, {}, fresh=True
            )
    spec = {}
    bind_review_budget(tmp_path, provider, True, spec, fresh=True)
    bind_review_budget(tmp_path, provider, True, spec)


def test_existing_runs_without_review_keep_their_identity(tmp_path):
    provider = OpenAIDecisionProvider(tmp_path, budget_usd=1)
    spec = {"phrase": "fog"}
    initial = set(tmp_path.iterdir())
    bind_review_budget(tmp_path, provider, False, spec, fresh=True)
    bind_review_budget(tmp_path, None, None, spec)
    assert spec == {"phrase": "fog"}
    assert set(tmp_path.iterdir()) == initial


def test_reviewed_image_run_checks_budget_before_writing_or_loading_a_model(
    tmp_path, monkeypatch
):
    host = SimpleNamespace(
        runtime=SimpleNamespace(identity={"model": "cpu"}), profile={}
    )
    receipts = tmp_path / "openai-readings"
    provider = OpenAIDecisionProvider(receipts, budget_usd=1)

    def interrupted(*args, **kwargs):
        provider.ledger.reserve(0.5)
        raise RuntimeError("writer interrupted")

    monkeypatch.setattr(image_run, "author_grid", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        image_run.ImageRun(tmp_path, host, "mist", provider, review_teachers=True)
    assert not (tmp_path / "spec.json").exists()
    with pytest.raises(SystemExit):
        image_cli.entry(
            ["--vibe", "mist", "--output", str(tmp_path), "--judge-provider", "openai"],
            product="fixture",
            env_model="TEST_IMAGE_MODEL",
            default_model="fixture",
            host_factory=lambda _: pytest.fail("model loaded before budget validation"),
        )
    monkeypatch.setattr(image_run, "author_grid", lambda *a, **kw: {"teaching": []})
    resumed = OpenAIDecisionProvider(receipts, budget_ledger=provider.ledger.path)
    fresh = image_run.ImageRun(tmp_path, host, "mist", resumed, review_teachers=True)
    assert (
        image_run.ImageRun(tmp_path, host, "mist", resumed).identity == fresh.identity
    )
    with pytest.raises(ValueError, match="original"):
        image_run.ImageRun(tmp_path, host, "mist", OpenAIDecisionProvider(receipts))
    assert resumed.ledger.read()["accounting"]["usd_reserved"] == 0.5
