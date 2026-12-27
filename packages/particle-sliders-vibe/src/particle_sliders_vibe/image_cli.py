"""Product CLI for creating one character-vibe slider from a phrase."""
import argparse
from pathlib import Path
import os
import re

from . import collection_lock
from .image_budget import check_budget_args
from .openai_judge import add_judge_cli_args, build_judge_provider


def entry(argv, *, product, env_model, default_model, host_factory, provider=None):
    p = argparse.ArgumentParser(prog=product)
    p.add_argument("--vibe", required=True, metavar="PHRASE", help="train a slider for a visual effect")
    p.add_argument("--model",type=Path,default=os.environ.get(env_model,default_model))
    p.add_argument("--output",type=Path,help="run directory to create or resume")
    p.add_argument("--measure", action="store_true", help="print held-out ranking and confirmation scores")
    p.add_argument("--review-teachers", action=argparse.BooleanOptionalAction, default=None,
                   help="review existing OFF/ON pairs before training (additional judge calls, no new renders). "
                        "Off for new runs unless requested. Resumes follow their saved choice.")
    p.add_argument("--finish-review-early", action="store_true",
                   help="freeze a paused teacher review with saved answers only. "
                        "Ordinary training and evaluation costs still apply.")
    add_judge_cli_args(p)
    a = p.parse_args(argv)
    if not a.vibe.strip():
        p.error("provide a nonempty phrase")
    if a.finish_review_early and a.review_teachers is False:
        p.error("--finish-review-early cannot disable review on a saved run")
    slug = re.sub(r"[^\w-]+","-",a.vibe.strip()).strip("-") or "slider"
    root = (a.output or Path.cwd()/"vibes"/product/slug).resolve()
    check_budget_args(p, a, provider, root)
    if provider is None:
        provider = build_judge_provider(
            judge_provider=a.judge_provider,
            receipts=root / "openai-readings",
            openai_model=a.openai_model,
            openai_key_file=a.openai_key_file,
            budget_ledger=a.budget_ledger,
            budget_usd=a.budget_usd,
            study_id=f"image-vibe:{product}:{slug}",
        )
    # Captures must exactly replay the selected images, also after process restart.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from .image_run import ImageRun
    from .image_workflow import finish
    with collection_lock(root):
        host = host_factory(a.model)
        try:
            run = ImageRun(root, host, a.vibe, provider=provider, review_teachers=a.review_teachers,
                           finish_review_early=a.finish_review_early)
            result = finish(run, measure=a.measure)
            print(result["slider"]["path"],"alpha",result["alpha"],flush=True)
            print("Teacher comparisons", run.root / "teachers.html", flush=True)
            if run.identity.get("teacher_review"):
                from . import read_json
                review = read_json(run.root / "teachers.json")["teacher_review"]
                label = "Paired review (finished early)" if review["finished_early"] else "Paired review"
                print(f"{label} checked {review['checked']} pairs and replaced "
                      f"{review['replaced']} training examples.", flush=True)
            if a.measure:
                for panel in ("ranking", "confirmation"):
                    measured = result[panel]
                    print(f"{panel} score {measured['score']:.4f}, "
                          f"{measured['working']}/{len(measured['rows'])} working", flush=True)
                structure = result["structure_summary"]
                print(f"Structure: {structure['pass']} intact, {structure['fail']} broken, "
                      f"{structure['unmeasured']} uncertain", flush=True)
        finally:
            host.runtime.mixer.close()
