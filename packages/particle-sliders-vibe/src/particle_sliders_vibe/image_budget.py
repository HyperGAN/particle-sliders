"""Keep the same spend guard on reviewed image runs, including writer retries."""

import math

from . import digest, read_json, write_json
from .openai_judge import BudgetLedger

_MARKER = "teacher-review-budget.json"


def check_budget_args(parser, args, provider, root):
    """Check the image CLI before the provider can initialize a new ledger."""
    limit = args.budget_usd
    guarded = any(
        (directory / _MARKER).exists() for directory in (root, root / "scene-v2")
    )
    if limit is None and args.budget_ledger is None:
        if guarded and provider is None:
            parser.error("Resume with the original --budget-ledger or --budget-usd")
        return
    if provider is not None or args.judge_provider != "openai":
        parser.error(
            "--budget-usd and --budget-ledger require --judge-provider openai "
            "without an injected provider"
        )
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("--budget-usd must be finite and non-negative")

    path = args.budget_ledger or root / "openai-readings" / "budget-ledger.json"
    if path.is_file():
        ceiling = BudgetLedger(path).read()["caps"]["usd_limit"]
        if limit is not None and ceiling > limit:
            parser.error("The existing budget ledger ceiling exceeds --budget-usd")
    elif guarded:
        # Passing --budget-usd would otherwise silently replace lost accounting.
        parser.error(
            "Restore the original teacher review budget ledger before resuming"
        )
    elif limit is None:
        parser.error("A new --budget-ledger requires --budget-usd")


def bind_review_budget(root, provider, review, identity, *, fresh=False):
    """Bind the ledger before paid prompt writing and verify it on every resume.

    The provider's configuration deliberately excludes its local ledger. Keep the
    path private and track only stable controls, never balances or reservations.
    """
    marker = root / _MARKER
    ledger = getattr(provider, "ledger", None) if review else None
    saved = identity.get("teacher_budget")
    if not isinstance(ledger, BudgetLedger):
        if saved is not None or marker.exists():
            raise ValueError("Resume with the original teacher review budget ledger")
        return

    record = ledger.read()
    caps = record["caps"]
    if ledger.usd_limit is not None and caps["usd_limit"] > ledger.usd_limit:
        raise ValueError(
            "The existing budget ledger ceiling exceeds the requested limit"
        )
    guard = {
        "ledger": digest(str(ledger.path)),
        "scope": digest(record.get("scope")),
        "usd_limit": caps["usd_limit"],
        "max_judge_calls": caps["max_judge_calls"],
    }
    if marker.exists():
        if read_json(marker) != guard:
            raise ValueError("Teacher review budget ledger or caps changed")
    elif fresh:
        # The full spec does not exist yet if the writer is interrupted.
        write_json(marker, guard)
    else:
        raise ValueError("Missing teacher review budget record")
    if fresh:
        identity["teacher_budget"] = guard
    elif saved != guard:
        raise ValueError("Teacher review budget does not match the saved run")
