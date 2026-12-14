"""Native text prompt and vibe entry point."""

import argparse
from pathlib import Path

from . import read_json
from .openai_judge import add_judge_cli_args, build_judge_provider
from .text_backend import available_text_backends, writes_text_prompts
from .text_replies import LEGACY_REPLY_TOKENS, training_reply_limit


def main(argv=None, *, model=None):
    parser = argparse.ArgumentParser()
    if model is None:
        choices = {"glimmer", "tiny-aya", "inkling-2-mini"} | available_text_backends()
        parser.add_argument("--model", required=True, choices=sorted(choices))
    else:
        parser.set_defaults(model=model)
    parser.add_argument("--snapshot", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vibe", help="Train the style described in this phrase")
    mode.add_argument("--prompt", help="Generate a reply")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--frozen-source",
        type=Path,
        help="Use verified teacher targets from a previous run of this same vibe",
    )
    source.add_argument(
        "--teacher-source",
        type=Path,
        help="Continue an interrupted teacher search into --out",
    )
    source.add_argument(
        "--resume-fit",
        action="store_true",
        help="Finish qualification or publication in the existing --out run",
    )
    source.add_argument(
        "--fit-source",
        type=Path,
        help="Finish qualification or publication from an existing fit into a new --out",
    )
    parser.add_argument(
        "--g-lr", type=float, help="Generator rate for a fresh training candidate"
    )
    parser.add_argument("--d-lr", type=float, help="Critic rate for a fresh candidate")
    parser.add_argument("--steps", type=int, help="Number of training updates")
    parser.add_argument("--horizon", type=int, help="Optimizer schedule length")
    parser.add_argument("--seed", type=int, help="Training initialization seed")
    parser.add_argument("--out", type=Path, help="Training directory")
    parser.add_argument("--adapter", type=Path, help="A saved text vibe adapter")
    parser.add_argument(
        "--strength", type=float, help="Strength relative to the adapter's searched alpha (1.0 = the searched best)"
    )
    add_judge_cli_args(parser)
    args = parser.parse_args(argv)
    if args.vibe is not None and (
        not args.vibe.strip()
        or args.out is None
        or args.adapter
        or args.strength is not None
    ):
        parser.error("--vibe requires a phrase and --out")
    recipe_options = (args.g_lr, args.d_lr, args.steps, args.horizon, args.seed)
    recovering_fit = args.resume_fit or args.fit_source is not None
    if recovering_fit and any(value is not None for value in recipe_options):
        parser.error("Fit recovery uses the committed fit recipe")
    if args.prompt is not None and (
        args.out
        or args.frozen_source
        or args.teacher_source
        or recovering_fit
        or any(value is not None for value in recipe_options)
        or not args.prompt.strip()
        or (args.strength is not None and not args.adapter)
    ):
        parser.error("--prompt takes an optional --adapter and its --strength")
    from .text_device import text_host
    from .text_workflow import prepare_text_prompts, train_vibe

    def progress(stage, step, total, message):
        print(f"{stage} {step}/{total} {message}", flush=True)

    provider = None
    if args.vibe and args.judge_provider == "openai":
        provider = build_judge_provider(
            judge_provider=args.judge_provider,
            receipts=args.out / "openai-readings",
            openai_model=args.openai_model,
            openai_key_file=args.openai_key_file,
            budget_ledger=args.budget_ledger,
            budget_usd=args.budget_usd,
            study_id=f"text-vibe:{args.model}",
        )
    plan = None
    if (
        args.vibe and writes_text_prompts(args.model)
        and args.frozen_source is None and args.teacher_source is None
        and not recovering_fit
    ):
        plan = prepare_text_prompts(
            args.model, args.out, args.vibe, progress, provider=provider, complete_replies=True
        )
    receipt = None
    if args.resume_fit or args.fit_source:
        receipt = (args.fit_source or args.out) / "fit-complete.json"
    elif args.teacher_source or args.frozen_source:
        receipt = (args.teacher_source or args.frozen_source) / "teachers.json"
    host_options = {}
    if receipt is not None and receipt.is_file():
        binding = read_json(receipt).get("binding") or {}
        budget = binding.get("max_tokens", LEGACY_REPLY_TOKENS)
        if type(budget) is not int or not 1 <= budget <= training_reply_limit(args.model):
            parser.error("Saved text run has an invalid reply budget")
        host_options["max_tokens"] = budget
    with text_host(args.model, args.snapshot, **host_options) as host:
        if args.vibe:
            from .text_distill import distill_text_vibe

            train_kwargs = dict(
                progress=progress,
                frozen_source=args.frozen_source,
                teacher_source=args.teacher_source,
                require_teacher_binding=True,
                resume_fit=args.resume_fit,
                fit_source=args.fit_source,
                generator_lr=args.g_lr,
                critic_lr=args.d_lr,
                steps=args.steps,
                horizon=args.horizon,
                seed=args.seed,
                teaching_plan=plan,
            )
            if provider is not None:
                train_kwargs["provider"] = provider
            path, _ = train_vibe(host, args.vibe, args.out, **train_kwargs)
            regular, _, _ = distill_text_vibe(host, args.out, progress=progress)
            print(regular)
            print(path)
        else:
            strengths = {}
            if args.adapter:
                meta = host.load_adapter("slider", args.adapter)
                # A calibrated export serves its searched alpha at 1.0; an older
                # export keeps the manual raw default it always had.
                default = 1.0 if "alpha_detail" in meta else meta.get("alpha", 1.0)
                strengths["slider"] = args.strength if args.strength is not None else default
            print(host.reply(args.prompt, strengths=strengths)["text"])


if __name__ == "__main__":
    main()
