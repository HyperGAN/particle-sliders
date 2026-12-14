#!/usr/bin/env python3
"""Publish particle-sliders Forge evidence to Hugging Face Dataset & Static Space.

Usage:
  CUDA_VISIBLE_DEVICES="" python3 ops/hf_publish.py --dry-run --deploy-space
  CUDA_VISIBLE_DEVICES="" python3 ops/hf_publish.py --deploy-space

Pure stdlib when staging/dry-running; uses lazy `pyarrow` (for zstd Parquet)
and `huggingface_hub` (for live uploads). Zero secrets are ever logged or sent
outside local Hugging Face client authentication.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
FORGE_SRC = REPO_ROOT / "packages" / "particle-sliders-forge" / "src"
if str(FORGE_SRC) not in sys.path:
    sys.path.insert(0, str(FORGE_SRC))

from particle_sliders_forge.hf_publish import (  # noqa: E402
    DEFAULT_DATASET_REPO,
    DEFAULT_SPACE_REPO,
    publish_to_hf,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ops/hf_publish.py",
        description="Stage and publish particle-sliders Forge evidence to Hugging Face.",
    )
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root path")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="Target HF Dataset repo id")
    parser.add_argument("--space-repo", default=DEFAULT_SPACE_REPO, help="Target HF Static Space repo id")
    parser.add_argument("--dry-run", action="store_true", help="Stage and validate locally with zero network calls")
    parser.add_argument("--deploy-space", action="store_true", help="Validate and deploy static Space in ops/hf_space/")
    parser.add_argument("--space-dir", type=Path, default=None, help="Static Space source directory")
    parser.add_argument(
        "--include-cas",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stage verified local CAS blobs referenced by committed receipts",
    )
    parser.add_argument("--cas-root", type=Path, default=None, help="Override local CAS root directory")
    parser.add_argument("--staging-dir", type=Path, default=None, help="Keep staged dataset bundle in this directory")
    parser.add_argument("--receipt-out", type=Path, default=None, help="Override psf-publication-v1 receipt path")
    parser.add_argument("--commit-message", default=None, help="Custom Hugging Face commit message")
    parser.add_argument("--no-verify", action="store_true", help="Skip live HTTP verification after upload")
    parser.add_argument("--require-parquet", action="store_true", help="Require pyarrow Parquet output")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    receipt = publish_to_hf(
        args.repo_root,
        dataset_repo=args.dataset_repo,
        space_repo=args.space_repo,
        dry_run=args.dry_run,
        include_cas=args.include_cas,
        cas_root=args.cas_root,
        deploy_space=args.deploy_space,
        space_dir=args.space_dir,
        staging_dir=args.staging_dir,
        receipt_path=args.receipt_out,
        commit_message=args.commit_message,
        verify_live=not args.no_verify,
        require_parquet=args.require_parquet,
    )
    if args.as_json:
        print(json.dumps(receipt, indent=2, sort_keys=True))
        return 0

    mode = "DRY RUN" if receipt["dry_run"] else "PUBLISHED"
    print(f"[{mode}] Dataset: {receipt['dataset_repo']} (format={receipt['tabular_format']}, files={len(receipt['files'])})")
    print(f"  Core SHA:    {receipt['core_sha']}")
    print(f"  HF Revision: {receipt['hf_revision'] or 'dry-run (not uploaded)'}")
    print(f"  CAS Staged:  {receipt['cas_staged_count']} (missing refs: {len(receipt['cas_missing_refs'])})")
    for rel, meta in sorted(receipt["files"].items()):
        extra = f", rows={meta['rows']}" if "rows" in meta else ""
        print(f"    - {rel} ({meta['bytes']} B, sha256={meta['sha256'][:12]}{extra})")
    if receipt.get("space_deployment"):
        sp = receipt["space_deployment"]
        print(f"[{mode}] Space:   {sp['space_repo']} ({sp['file_count']} files from {sp['source_dir']})")
    if receipt.get("receipt_path"):
        print(f"  Receipt:     {receipt['receipt_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
