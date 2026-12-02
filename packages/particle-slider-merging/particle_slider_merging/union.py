"""Lossless routed union storage. Native loaders receive their original files."""

from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory

from safetensors import safe_open

SCHEMA = "particle-slider-native-union-v1"
_METADATA_KEY = "particle_slider_union"
_DIGEST = re.compile("[0-9a-f]{64}")
_HEADER_LIMIT = 100_000_000


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def strength(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("slider strength must be a finite number")
    return float(value)


def _copy_hash(src, dst=None, count=None):
    digest = sha256()
    remaining = count
    while remaining is None or remaining > 0:
        chunk = src.read(2**20 if remaining is None else min(2**20, remaining))
        if not chunk:
            if remaining:
                raise ValueError("truncated native file")
            break
        digest.update(chunk)
        if dst is not None:
            dst.write(chunk)
        if remaining is not None:
            remaining -= len(chunk)
    return digest.hexdigest()


def file_hash(path):
    with Path(path).open("rb") as src:
        return _copy_hash(src)


def _header(stream):
    prefix = stream.read(8)
    if len(prefix) != 8:
        return None
    length = struct.unpack("<Q", prefix)[0]
    if not 2 <= length <= _HEADER_LIMIT or stream.read(1) != b"{":
        return None
    data = stream.read(length - 1)
    if len(data) != length - 1:
        return None
    try:
        header = json.loads(b"{" + data)
    except (ValueError, UnicodeError):
        return None
    return header if isinstance(header, dict) else None


def _union_meta(header):
    metadata = header.get("__metadata__") if header is not None else None
    return metadata.get(_METADATA_KEY) if isinstance(metadata, dict) else None


def is_union(path):
    with Path(path).open("rb") as stream:
        return _union_meta(_header(stream)) is not None


def _safe_name(name):
    if (
        not isinstance(name, str)
        or name in ("", ".", "..")
        or "/" in name
        or "\\" in name
        or "\0" in name
        or len(name.encode("utf8")) > 255
    ):
        raise ValueError("invalid embedded native filename")


def _manifest(header, model):
    raw = _union_meta(header)
    if not isinstance(raw, str):
        raise ValueError("expected a native particle union")
    value = json.loads(raw)
    if (
        not isinstance(value, dict)
        or value.get("schema") != SCHEMA
        or not isinstance(value.get("model"), str)
        or not value["model"]
        or model is not None
        and value["model"] != model
    ):
        raise ValueError("incompatible particle union model or schema")
    leaves = value.get("leaves")
    if not isinstance(leaves, list) or len(leaves) < 2:
        raise ValueError("particle union requires at least two contributions")
    used = set()
    for leaf in leaves:
        if not isinstance(leaf, dict) or not strength(leaf.get("weight")):
            raise ValueError("invalid particle union contribution")
        companions = leaf.get("companions")
        if not isinstance(companions, list):
            raise ValueError("invalid particle union companion files")
        names = set()
        for item in [leaf.get("file"), *companions]:
            if not isinstance(item, dict):
                raise ValueError("invalid native file record")
            name, digest = item.get("name"), item.get("sha256")
            _safe_name(name)
            if name in names or not isinstance(digest, str) or not _DIGEST.fullmatch(digest):
                raise ValueError("invalid or duplicate native file record")
            names.add(name)
            tensor = header.get(digest, {})
            if (
                tensor.get("dtype") != "U8"
                or not isinstance(tensor.get("shape"), list)
                or len(tensor["shape"]) != 1
                or tensor["shape"][0] <= 0
            ):
                raise ValueError("invalid embedded native file tensor")
            used.add(digest)
    if set(header) != used | {"__metadata__"}:
        raise ValueError("unexpected tensor in native union")
    return value


def read_manifest(path, *, model=None):
    """Read model, cohort and ordered leaf metadata; extraction checks byte hashes."""
    with safe_open(str(path), framework="np"):
        pass
    with Path(path).open("rb") as stream:
        return _manifest(_header(stream), model)


@contextmanager
def open_union(path, *, model=None):
    """Restore checksum-verified native artifacts and sidecars for one inference lifetime."""
    with safe_open(str(path), framework="np"):
        pass
    with Path(path).open("rb") as stream, TemporaryDirectory(prefix="particle-union-") as scratch:
        header = _header(stream)
        manifest = _manifest(header, model)
        data_start = stream.tell()
        root = Path(scratch)
        cached, restored = {}, {}
        leaves = []
        for leaf in manifest["leaves"]:
            files = [leaf["file"], *leaf["companions"]]
            key = tuple((item["name"], item["sha256"]) for item in files)
            if key not in restored:
                directory = root / str(len(restored))
                directory.mkdir()
                for name, digest in key:
                    dst = directory / name
                    if digest in cached:
                        dst.hardlink_to(cached[digest])
                    else:
                        begin, end = header[digest]["data_offsets"]
                        stream.seek(data_start + begin)
                        with dst.open("xb") as out:
                            if _copy_hash(stream, out, end - begin) != digest:
                                raise ValueError("embedded native file digest differs")
                        cached[digest] = dst
                restored[key] = directory / key[0][0]
            leaves.append((restored[key], leaf["weight"]))
        yield tuple(leaves)


@contextmanager
def _expanded_sources(sources, model):
    with ExitStack() as stack:
        result, cache = [], {}
        for path, outer in sources:
            outer = strength(outer)
            if not outer:
                continue
            path = Path(path).resolve(strict=True)
            if path not in cache:
                if is_union(path):
                    manifest = read_manifest(path, model=model)
                    leaves = stack.enter_context(open_union(path, model=model))
                    cache[path] = [
                        (
                            source,
                            inner,
                            tuple(source.parent / f["name"] for f in record["companions"]),
                            manifest["cohort"],
                        )
                        for (source, inner), record in zip(leaves, manifest["leaves"], strict=True)
                    ]
                else:
                    cache[path] = [(path, 1.0, (), None)]
            for source, inner, sidecars, identity in cache[path]:
                result.append((source, strength(inner * outer), sidecars, identity))
        yield result


@contextmanager
def open_rack(sources, *, model):
    """Expand a native rack. Apply each signed strength to its own native controls."""
    with _expanded_sources(sources, model) as rack:
        yield tuple((path, weight) for path, weight, _, _ in rack)


def write_union(request, *, validate=None, companions=None):
    """Write a flat exact union. validate(path, model) returns the native cohort.

    companions(path) optionally returns sibling files required by the original loader.
    Model-specific providers wire open_rack into their native additive inference path.
    """
    model = request["model"]
    if not isinstance(model, str) or not model:
        raise ValueError("a particle union requires a model ID")
    blobs, leaves = {}, []
    cohort = None
    sources = []
    for source in request["sources"]:
        path = Path(source["path"])
        if source.get("sha256") and source["sha256"] != file_hash(path):
            raise ValueError("source file differs from merge request")
        sources.append((path, source["weight"]))
    with _expanded_sources(sources, model) as rack:
        if len(rack) < 2:
            raise ValueError("at least two active sources are required")
        verified = {}
        for path, weight, archived_companions, archived_identity in rack:
            if path not in verified:
                identity = validate(path, model) if validate is not None else archived_identity
                comparable = _json(identity)
                if cohort is not None and comparable != cohort:
                    raise ValueError("native adapter cohorts differ")
                cohort = comparable
                sidecars = companions(path) if companions is not None else ()
                files = [path, *dict.fromkeys([*archived_companions, *map(Path, sidecars)])]
                records, names = [], set()
                for item in files:
                    item = Path(item)
                    if item.parent != path.parent or item.name in names or not item.is_file():
                        raise ValueError("native companions must be distinct sibling files")
                    _safe_name(item.name)
                    names.add(item.name)
                    digest = file_hash(item)
                    records.append({"name": item.name, "sha256": digest})
                    blobs.setdefault(digest, item)
                verified[path] = records
            records = verified[path]
            leaves.append({"file": records[0], "companions": records[1:], "weight": weight})
        manifest = {
            "schema": SCHEMA,
            "model": model,
            "cohort": json.loads(cohort),
            "leaves": leaves,
        }
        header = {"__metadata__": {_METADATA_KEY: _json(manifest)}}
        offset = 0
        for digest, path in sorted(blobs.items()):
            size = path.stat().st_size
            if size <= 0:
                raise ValueError("empty native adapter file")
            header[digest] = {
                "dtype": "U8",
                "shape": [size],
                "data_offsets": [offset, offset + size],
            }
            offset += size
        encoded = _json(header).encode()
        encoded += b" " * (-len(encoded) % 8)
        if len(encoded) > _HEADER_LIMIT:
            raise ValueError("union metadata exceeds the safetensors header limit")
        output = Path(request["output"])
        with TemporaryDirectory(dir=output.parent, prefix=".union-") as scratch:
            pending = Path(scratch) / "union.safetensors"
            with pending.open("xb") as out:
                out.write(struct.pack("<Q", len(encoded)))
                out.write(encoded)
                for digest, path in sorted(blobs.items()):
                    with path.open("rb") as src:
                        if _copy_hash(src, out) != digest:
                            raise ValueError("native input changed during merge")
            with open_union(pending, model=model) as restored:
                if len(restored) != len(leaves):
                    raise ValueError("native contribution count changed during export")
            os.link(pending, output)
    return {
        "method": "exact_native_union",
        "scores": {},
        "leaf_count": len(leaves),
        "unique_files": len(blobs),
    }
