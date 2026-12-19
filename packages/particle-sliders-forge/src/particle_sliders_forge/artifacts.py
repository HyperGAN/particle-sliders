"""Local NVMe Content-Addressed Storage (CAS) and opt-in Hugging Face Dataset mirror.

Mirrors ParticleGAN's ``artifact_resolver.py`` discipline:
- Local CAS layout: ``$SLIDER_FORGE_CAS/sha256/<ab>/<hash>``
- Private HF Dataset hydration: ``hf://datasets/<repo>@<rev>/<path>`` (strictly opt-in)
- Always verifies exact SHA-256 + byte size before committing or returning bytes
- Fail-closed ``MISSING`` status on absent blobs (never silently reruns)
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shutil
import tarfile
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

from .schemas import parse_sha256_ref, sha256_file

HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
HF_REV_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
HF_URI_RE = re.compile(r"^hf://datasets/([^/@]+/[^/@]+)(?:@([^/]+))?/(.+)$")


class ArtifactStatus(StrEnum):
    PRESENT = "PRESENT"
    MISSING = "MISSING"
    CORRUPT = "CORRUPT"


class ArtifactError(RuntimeError):
    """Fail-closed error carrying explicit ``MISSING`` / ``INVALID`` / ``CORRUPT`` status."""

    def __init__(self, status: str, message: str) -> None:
        self.status = status
        super().__init__(f"[{status}] {message}")


@dataclass(frozen=True)
class FileRecord:
    path: str
    bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ArtifactError("INVALID", "FileRecord.path must be a non-empty string")
        if type(self.bytes) is not int or self.bytes < 0:
            raise ArtifactError("INVALID", "FileRecord.bytes must be a non-negative integer")
        normalized = parse_sha256_ref(self.sha256)
        object.__setattr__(self, "sha256", normalized)

    @classmethod
    def from_path(cls, path: str | Path) -> FileRecord:
        p = Path(path)
        digest, size = sha256_file(p)
        return cls(path=str(p), bytes=size, sha256=digest)

    def verify(self, target_path: str | Path | None = None) -> None:
        p = Path(self.path if target_path is None else target_path)
        if not p.is_file():
            raise ArtifactError(ArtifactStatus.MISSING.value, f"artifact file not found: {p}")
        digest, size = sha256_file(p)
        if digest != self.sha256 or size != self.bytes:
            raise ArtifactError(
                ArtifactStatus.CORRUPT.value,
                f"integrity mismatch for {p}: expected ({self.sha256}, {self.bytes}B), got ({digest}, {size}B)",
            )

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class HfDatasetLocator:
    repo: str
    path: str
    revision: str = "main"
    repo_type: str = "dataset"

    def __post_init__(self) -> None:
        if not HF_REPO_RE.fullmatch(self.repo):
            raise ArtifactError("INVALID", f"invalid HF dataset repo id: {self.repo!r}")
        if self.repo_type != "dataset":
            raise ArtifactError("INVALID", f"HF CAS mirror requires repo_type='dataset', got {self.repo_type!r}")
        if not HF_REV_RE.fullmatch(self.revision) or ".." in self.revision.split("/"):
            raise ArtifactError("INVALID", f"invalid HF revision: {self.revision!r}")
        clean_path = validate_relative_posix_path(self.path)
        object.__setattr__(self, "path", clean_path)

    @property
    def uri(self) -> str:
        return f"hf://datasets/{self.repo}@{self.revision}/{self.path}"

    @classmethod
    def parse_uri(cls, uri: str) -> HfDatasetLocator:
        match = HF_URI_RE.fullmatch(uri.strip())
        if not match:
            raise ArtifactError("INVALID", f"invalid HF dataset URI: {uri!r}")
        repo, rev, rel_path = match.group(1), match.group(2) or "main", match.group(3)
        return cls(repo=repo, path=rel_path, revision=rev)

    def to_dict(self) -> dict[str, str]:
        return {
            "repo": self.repo,
            "path": self.path,
            "revision": self.revision,
            "repo_type": self.repo_type,
            "uri": self.uri,
        }


def validate_relative_posix_path(value: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ArtifactError("INVALID", f"unsafe relative artifact path: {value!r}")
    p = PurePosixPath(value)
    if p.is_absolute() or any(part in {"", ".", ".."} for part in value.rstrip("/").split("/")):
        raise ArtifactError("INVALID", f"unsafe relative artifact path: {value!r}")
    return p.as_posix()


def verify_tar_safety(archive_path: Path) -> list[str]:
    """Validate that a tar archive contains only safe relative regular files/dirs."""
    members: list[str] = []
    with tarfile.open(archive_path, mode="r:*") as tf:
        seen: set[str] = set()
        for member in tf.getmembers():
            rel = validate_relative_posix_path(member.name)
            if rel in seen or not (member.isfile() or member.isdir()):
                raise ArtifactError("INVALID", f"unsafe or duplicate tar member: {member.name!r}")
            seen.add(rel)
            members.append(rel)
    return members


@contextmanager
def _lock_file(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def default_cas_root() -> Path:
    env = os.environ.get("SLIDER_FORGE_CAS", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".cache" / "slider-forge" / "cas").resolve()


class ArtifactStore:
    """Content-addressed local NVMe CAS with opt-in HF Dataset hydration."""

    def __init__(self, root: str | Path | None = None, *, hf_repo: str | None = None, hf_rev: str = "main") -> None:
        self.root = Path(root).expanduser().resolve() if root is not None else default_cas_root()
        self.hf_repo = hf_repo or os.environ.get("SLIDER_FORGE_HF_REPO", "").strip() or None
        self.hf_rev = os.environ.get("SLIDER_FORGE_HF_REV", "").strip() or hf_rev

    def cas_path(self, sha256_ref: str) -> Path:
        digest = parse_sha256_ref(sha256_ref)
        return self.root / "sha256" / digest[:2] / digest

    def put_bytes(self, data: bytes) -> FileRecord:
        digest = hashlib.sha256(data).hexdigest()
        target = self.cas_path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        lock = target.parent / f".{digest}.lock"
        with _lock_file(lock):
            if target.is_file():
                existing_sha, existing_len = sha256_file(target)
                if existing_sha == digest and existing_len == len(data):
                    return FileRecord(path=str(target), bytes=len(data), sha256=digest)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{digest}.", dir=target.parent)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, target)
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
        return FileRecord(path=str(target), bytes=len(data), sha256=digest)

    def put(self, source_path: str | Path) -> FileRecord:
        src = Path(source_path)
        if not src.is_file():
            raise ArtifactError(ArtifactStatus.MISSING.value, f"cannot store missing file: {src}")
        digest, size = sha256_file(src)
        target = self.cas_path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)
        lock = target.parent / f".{digest}.lock"
        with _lock_file(lock):
            if target.is_file():
                ex_sha, ex_size = sha256_file(target)
                if ex_sha == digest and ex_size == size:
                    return FileRecord(path=str(target), bytes=size, sha256=digest)
            fd, tmp_name = tempfile.mkstemp(prefix=f".{digest}.", dir=target.parent)
            try:
                h = hashlib.sha256()
                written = 0
                with src.open("rb") as inp, os.fdopen(fd, "wb") as out:
                    for chunk in iter(lambda: inp.read(1024 * 1024), b""):
                        h.update(chunk)
                        out.write(chunk)
                        written += len(chunk)
                    out.flush()
                    os.fsync(out.fileno())
                if h.hexdigest() != digest or written != size:
                    raise ArtifactError(ArtifactStatus.CORRUPT.value, f"source mutated while hashing: {src}")
                os.replace(tmp_name, target)
            finally:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
        return FileRecord(path=str(target), bytes=size, sha256=digest)

    def inspect(self, sha256_ref: str, *, expected_bytes: int | None = None) -> dict[str, Any]:
        digest = parse_sha256_ref(sha256_ref)
        target = self.cas_path(digest)
        if not target.is_file():
            return {
                "status": ArtifactStatus.MISSING.value,
                "sha256": digest,
                "expected_bytes": expected_bytes,
                "actual_bytes": None,
                "cas_path": str(target),
            }
        actual_sha, actual_size = sha256_file(target)
        corrupt = actual_sha != digest or (expected_bytes is not None and actual_size != expected_bytes)
        return {
            "status": ArtifactStatus.CORRUPT.value if corrupt else ArtifactStatus.PRESENT.value,
            "sha256": digest,
            "actual_sha256": actual_sha,
            "expected_bytes": expected_bytes,
            "actual_bytes": actual_size,
            "cas_path": str(target),
        }

    def publish_spec(
        self,
        sha256_ref: str,
        *,
        hf_repo: str | None = None,
        hf_rev: str | None = None,
        prefix: str = "cas/sha256",
    ) -> dict[str, Any]:
        """Build a verified Hugging Face Dataset mirror publish descriptor."""
        digest = parse_sha256_ref(sha256_ref)
        info = self.inspect(digest)
        if info["status"] != ArtifactStatus.PRESENT.value:
            raise ArtifactError(info["status"], f"cannot build publish spec for {digest}: status={info['status']}")
        repo = hf_repo or self.hf_repo
        if not repo:
            raise ArtifactError("INVALID", "hf_repo is required (pass --hf-repo or set SLIDER_FORGE_HF_REPO)")
        locator = HfDatasetLocator(
            repo=repo,
            path=f"{prefix.strip('/')}/{digest[:2]}/{digest}",
            revision=hf_rev or self.hf_rev,
        )
        return {
            "sha256": digest,
            "bytes": info["actual_bytes"],
            "local_cas_path": info["cas_path"],
            "hf": locator.to_dict(),
        }

    def hydrate(
        self,
        sha256_ref: str,
        *,
        expected_bytes: int | None = None,
        dest: str | Path | None = None,
        hf_uri: str | None = None,
        allow_hf: bool = False,
        hf_downloader: Callable[[HfDatasetLocator], Path] | None = None,
        verify_tar: bool = False,
    ) -> dict[str, Any]:
        """Resolve an artifact byte-exactly from local CAS or opt-in HF Dataset mirror.

        Always fails closed with ``ArtifactError("MISSING", ...)`` when the blob
        cannot be resolved and verified.
        """
        digest = parse_sha256_ref(sha256_ref)
        info = self.inspect(digest, expected_bytes=expected_bytes)
        source_kind = "local_cas"

        if info["status"] == ArtifactStatus.CORRUPT.value:
            raise ArtifactError(
                ArtifactStatus.CORRUPT.value,
                f"local CAS blob corrupt for {digest}: {info}",
            )

        if info["status"] == ArtifactStatus.MISSING.value:
            locator: HfDatasetLocator | None = None
            if hf_uri:
                if not allow_hf:
                    raise ArtifactError(
                        ArtifactStatus.MISSING.value,
                        f"artifact {digest} missing in local CAS (HF hydration requires explicit allow_hf=True)",
                    )
                locator = HfDatasetLocator.parse_uri(hf_uri)
            elif allow_hf and self.hf_repo:
                locator = HfDatasetLocator(
                    repo=self.hf_repo,
                    path=f"cas/sha256/{digest[:2]}/{digest}",
                    revision=self.hf_rev,
                )

            if locator is None:
                raise ArtifactError(
                    ArtifactStatus.MISSING.value,
                    f"artifact {digest} not present in local CAS {self.root} and no HF mirror enabled",
                )

            downloaded = self._download_from_hf(locator, hf_downloader=hf_downloader)
            dl_sha, dl_size = sha256_file(downloaded)
            if dl_sha != digest or (expected_bytes is not None and dl_size != expected_bytes):
                raise ArtifactError(
                    ArtifactStatus.CORRUPT.value,
                    f"HF blob integrity failure for {locator.uri}: expected ({digest}, {expected_bytes}), "
                    f"got ({dl_sha}, {dl_size})",
                )
            if verify_tar:
                verify_tar_safety(downloaded)
            rec = self.put(downloaded)
            info = self.inspect(rec.sha256, expected_bytes=expected_bytes)
            source_kind = locator.uri

        target = self.cas_path(digest)
        if verify_tar:
            verify_tar_safety(target)

        hydrated_path = str(target)
        if dest is not None:
            out_path = Path(dest)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(target, out_path)
            FileRecord(path=str(out_path), bytes=info["actual_bytes"], sha256=digest).verify()
            hydrated_path = str(out_path)

        return {
            "status": ArtifactStatus.PRESENT.value,
            "sha256": digest,
            "bytes": info["actual_bytes"],
            "source": source_kind,
            "cas_path": str(target),
            "hydrated_path": hydrated_path,
        }

    def _download_from_hf(
        self,
        locator: HfDatasetLocator,
        *,
        hf_downloader: Callable[[HfDatasetLocator], Path] | None = None,
    ) -> Path:
        if hf_downloader is not None:
            result = Path(hf_downloader(locator))
            if not result.is_file():
                raise ArtifactError(ArtifactStatus.MISSING.value, f"HF downloader returned missing file for {locator.uri}")
            return result
        try:
            from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ArtifactError(
                ArtifactStatus.MISSING.value,
                f"huggingface_hub not installed for opt-in HF hydration of {locator.uri}; "
                "install `particle-sliders-forge[hf]`",
            ) from exc
        try:
            downloaded = hf_hub_download(
                repo_id=locator.repo,
                filename=locator.path,
                revision=locator.revision,
                repo_type=locator.repo_type,
            )
        except Exception as exc:  # pragma: no cover - network path
            raise ArtifactError(
                ArtifactStatus.MISSING.value,
                f"HF download failed for {locator.uri}: {exc}",
            ) from exc
        return Path(downloaded)
