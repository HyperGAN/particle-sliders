#!/usr/bin/env python3
"""Validate and deploy the Particle Sliders Static Leaderboard Space to Hugging Face.

Validates required static Space assets (`README.md`, `index.html`, `app.js`,
`styles.css`) and `sdk: static` YAML frontmatter locally before deploying to
`HyperGAN/particle-sliders-leaderboard`, then HTTP-verifies live Space files.
Use `--dry-run` to validate and inspect the upload plan with zero network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
FORGE_SRC = REPO_ROOT / "packages" / "particle-sliders-forge" / "src"
if str(FORGE_SRC) not in sys.path:
    sys.path.insert(0, str(FORGE_SRC))

from particle_sliders_forge.hf_publish import (  # noqa: E402
    DEFAULT_SPACE_REPO,
    SPACE_IGNORE_PATTERNS,
    SPACE_REQUIRED_FILES,
    parse_space_frontmatter,
    validate_static_space_dir,
    verify_http_url,
)

DEFAULT_SPACE_ID = DEFAULT_SPACE_REPO
DEFAULT_COMMIT_MESSAGE = "Deploy Particle Sliders Forge Leaderboard Space"


def default_source_dir() -> Path:
    return Path(__file__).resolve().parent


def parse_frontmatter(readme_text: str) -> dict[str, Any]:
    return parse_space_frontmatter(readme_text)


def validate_space_dir(source_dir: Path) -> dict[str, Any]:
    frontmatter, _ = validate_static_space_dir(source_dir)
    return frontmatter


def collect_upload_files(source_dir: Path) -> list[dict[str, Any]]:
    _, files = validate_static_space_dir(source_dir)
    return files


def deploy_space(
    source_dir: Path | None = None,
    space_id: str = DEFAULT_SPACE_ID,
    commit_message: str = DEFAULT_COMMIT_MESSAGE,
    *,
    dry_run: bool = False,
    verify_live: bool = True,
    api: Any = None,
    urlopen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Validate, deploy, and HTTP-verify `source_dir` on the Hugging Face Static Space."""
    resolved_dir = Path(source_dir).resolve() if source_dir is not None else default_source_dir()
    frontmatter, files = validate_static_space_dir(resolved_dir)
    total_bytes = sum(int(item["bytes"]) for item in files)

    result: dict[str, Any] = {
        "space_id": space_id,
        "space_url": f"https://huggingface.co/spaces/{space_id}",
        "source_dir": str(resolved_dir),
        "dry_run": bool(dry_run),
        "commit_message": commit_message,
        "frontmatter": frontmatter,
        "files": files,
        "file_count": len(files),
        "total_bytes": total_bytes,
        "ignore_patterns": list(SPACE_IGNORE_PATTERNS),
    }

    if dry_run:
        return result

    if api is None:
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required to deploy Spaces; install `particle-sliders-forge[hf]`"
            ) from exc
        api = HfApi()

    api.create_repo(
        repo_id=space_id,
        repo_type="space",
        space_sdk="static",
        private=False,
        exist_ok=True,
    )
    commit_info = api.upload_folder(
        folder_path=str(resolved_dir),
        repo_id=space_id,
        repo_type="space",
        commit_message=commit_message,
        ignore_patterns=list(SPACE_IGNORE_PATTERNS),
    )
    result["commit_oid"] = getattr(commit_info, "oid", None)
    result["commit_url"] = getattr(commit_info, "commit_url", None)

    if verify_live:
        verified: dict[str, Any] = {}
        for item in files:
            if item["path"] in SPACE_REQUIRED_FILES:
                raw_url = f"https://huggingface.co/spaces/{space_id}/raw/main/{item['path']}"
                verified[item["path"]] = verify_http_url(
                    raw_url,
                    expected_sha256=item["sha256"],
                    urlopen_fn=urlopen_fn,
                )
        result["verified_urls"] = verified
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space-id", default=DEFAULT_SPACE_ID, help="Target Hugging Face Space repo ID")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=default_source_dir(),
        help="Directory containing static Space files",
    )
    parser.add_argument("--commit-message", default=DEFAULT_COMMIT_MESSAGE, help="HF Space commit message")
    parser.add_argument("--dry-run", action="store_true", help="Validate files and print plan without uploading")
    parser.add_argument("--no-verify", action="store_true", help="Skip live HTTP verification after upload")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print structured JSON output")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report = deploy_space(
        source_dir=args.source_dir,
        space_id=args.space_id,
        commit_message=args.commit_message,
        dry_run=args.dry_run,
        verify_live=not args.no_verify,
    )
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    mode = "DRY RUN" if report["dry_run"] else "DEPLOYED"
    print(f"[{mode}] Space: {report['space_id']} ({report['space_url']})")
    print(f"Source: {report['source_dir']} ({report['file_count']} files, {report['total_bytes']} bytes)")
    for item in report["files"]:
        print(f"  - {item['path']} ({item['bytes']} bytes, sha256={item['sha256'][:12]})")
    if not report["dry_run"]:
        print(f"Commit OID: {report.get('commit_oid') or 'unchanged'}")
        if report.get("verified_urls"):
            print(f"HTTP Verified: {len(report['verified_urls'])} file(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
