"""Fast untracked SQLite recall index (`.forge_index.sqlite`) and `recall --query`."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from .compiler import detect_resettlement, load_repo_evidence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def _populate_connection(conn: sqlite3.Connection, repo_root: Path) -> dict[str, int]:
    data = load_repo_evidence(repo_root)
    resettlement = detect_resettlement(repo_root)

    conn.executescript(
        """
        CREATE TABLE entities (
            kind TEXT NOT NULL,
            entity_id TEXT NOT NULL,
            title TEXT NOT NULL,
            status TEXT NOT NULL,
            exact_keys TEXT NOT NULL,
            search_text TEXT NOT NULL,
            payload_json TEXT NOT NULL
        );
        CREATE INDEX idx_entities_kind ON entities(kind);
        CREATE INDEX idx_entities_id ON entities(entity_id);
        """
    )

    rows: list[tuple[str, str, str, str, str, str, str]] = []

    def _add(kind: str, eid: str, title: str, status: str, exact_keys: list[str], search_parts: list[str], payload: dict[str, Any]) -> None:
        ek = " ".join(k.lower() for k in exact_keys if k)
        st = " ".join(p.lower() for p in search_parts if p)
        rows.append((kind, eid, title, status, ek, st, json.dumps(payload, sort_keys=True)))

    for tid, t in sorted(data["theories"].theories.items()):
        rule_ids = [r.rule_id for r in t.operational_rules]
        _add(
            "theory",
            tid,
            t.title,
            t.kind,
            [tid, *rule_ids],
            [tid, t.title, t.description, *t.capabilities, *t.provenance, *rule_ids],
            t.to_dict(),
        )
        for rule in t.operational_rules:
            _add(
                "rule",
                rule.rule_id,
                rule.summary or rule.rule_id,
                rule.status,
                [rule.rule_id, tid, rule.seat],
                [rule.rule_id, tid, rule.seat, rule.track, rule.summary, *rule.evidence_readouts],
                {"theory_id": tid, **rule.to_dict()},
            )

    for cid, cap in sorted(data["capabilities"].capabilities.items()):
        _add(
            "capability",
            cid,
            cap.title,
            cap.seat,
            [cid, cap.seat],
            [cid, cap.title, cap.description, cap.track, cap.seat, *cap.modalities, *cap.theory_ids],
            cap.to_dict(),
        )

    for pid, probe in sorted(data["probes"].probes.items()):
        _add(
            "probe",
            pid,
            probe.title,
            probe.suite,
            [pid, probe.code_path],
            [pid, probe.title, probe.track, probe.seat, probe.code_path, *probe.isolates, *probe.exercises],
            {
                "probe_id": pid,
                "title": probe.title,
                "track": probe.track,
                "seat": probe.seat,
                "suite": probe.suite,
                "code_path": probe.code_path,
                "isolates": list(probe.isolates),
                "exercises": list(probe.exercises),
            },
        )

    for aid, (path, rdoc) in sorted(data["receipts"].items()):
        _add(
            "receipt",
            aid,
            f"{rdoc['candidate_id']} ({rdoc['stage']})",
            rdoc["outcome"]["verdict"],
            [aid, rdoc["candidate_id"], rdoc["control_id"], rdoc["study_id"]],
            [
                aid,
                rdoc["candidate_id"],
                rdoc["control_id"],
                rdoc["study_id"],
                rdoc["track"],
                rdoc["stage"],
                rdoc.get("probe_id") or "",
                rdoc["provenance"]["particlegan"]["version"],
                rdoc["provenance"]["particlegan"]["preset"],
                path.relative_to(repo_root).as_posix(),
            ],
            {"path": path.relative_to(repo_root).as_posix(), "receipt": rdoc},
        )

    for rid, (path, rdoc) in sorted(data["readouts"].items()):
        _add(
            "readout",
            rid,
            f"{rdoc['candidate_id']} vs {rdoc['control_id']}",
            rdoc["verdict"],
            [rid, rdoc["candidate_id"], rdoc["control_id"], rdoc["study_id"]],
            [
                rid,
                rdoc["candidate_id"],
                rdoc["control_id"],
                rdoc["study_id"],
                rdoc["track"],
                rdoc["cohort"]["modality"],
                rdoc["cohort"]["concept"],
                rdoc["cohort"]["particlegan_release"],
                rdoc["cohort"]["judge_id"],
                *rdoc.get("theory_ids", []),
                *rdoc.get("capability_ids", []),
            ],
            {"path": path.relative_to(repo_root).as_posix(), "readout": rdoc},
        )

    for sid, (path, sdoc) in sorted(data["studies"].items()):
        _add(
            "study",
            sid,
            f"{sdoc['candidate_id']} ({sdoc['status']})",
            sdoc["status"],
            [sid, sdoc["candidate_id"], sdoc["control_id"]],
            [sid, sdoc["candidate_id"], sdoc["control_id"], sdoc["track"], sdoc["status"], *sdoc.get("probe_ids", [])],
            {"path": path.relative_to(repo_root).as_posix(), "study": sdoc},
        )

    for pid, (path, pdoc) in sorted(data["proposals"].items()):
        _add(
            "proposal",
            pid,
            pdoc["title"],
            pdoc["status"],
            [pid, pdoc["theory_id"], pdoc["capability_id"]],
            [pid, pdoc["title"], pdoc["theory_id"], pdoc["capability_id"], pdoc["seat"], pdoc["status"]],
            {"path": path.relative_to(repo_root).as_posix(), "proposal": pdoc},
        )

    for stale in resettlement["stale_readouts"]:
        rid = stale["readout_id"]
        _add(
            "stale_upstream",
            rid,
            f"stale_upstream: {stale['candidate_id']}",
            "stale_upstream",
            [rid, stale["candidate_id"]],
            [rid, stale["candidate_id"], stale["track"], " ".join(stale["reasons"])],
            stale,
        )

    conn.executemany(
        "INSERT INTO entities (kind, entity_id, title, status, exact_keys, search_text, payload_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    return {"indexed_entities": len(rows)}


def build_recall_index(repo_root: str | Path, *, index_path: str | Path | None = None) -> dict[str, Any]:
    """Atomically rebuild untracked ``.forge_index.sqlite`` in <1s."""
    root = Path(repo_root).resolve()
    target = Path(index_path).resolve() if index_path is not None else (root / ".forge_index.sqlite")
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".forge_index.", suffix=".sqlite", dir=target.parent)
    os.close(fd)
    try:
        conn = sqlite3.connect(tmp_name)
        try:
            stats = _populate_connection(conn, root)
        finally:
            conn.close()
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return {"index_path": str(target), **stats}


def recall_query(
    repo_root: str | Path,
    query: str,
    *,
    index_path: str | Path | None = None,
    rebuild: bool = False,
    in_memory: bool = False,
) -> dict[str, Any]:
    """Query unified Forge recall index separating exact hits, related matches, in-flight studies, and stale rows."""
    root = Path(repo_root).resolve()
    needle = query.strip().lower()
    if not needle:
        raise ValueError("recall query must be non-empty")
    query_tokens = _tokens(needle)

    rebuilt = False
    if in_memory:
        conn = sqlite3.connect(":memory:")
        _populate_connection(conn, root)
        rebuilt = True
        used_path = ":memory:"
    else:
        target = Path(index_path).resolve() if index_path is not None else (root / ".forge_index.sqlite")
        if rebuild or not target.is_file():
            build_recall_index(root, index_path=target)
            rebuilt = True
        conn = sqlite3.connect(str(target))
        used_path = str(target)

    exact_records: list[dict[str, Any]] = []
    related_matches: list[dict[str, Any]] = []
    in_flight_studies: list[dict[str, Any]] = []
    stale_upstream: list[dict[str, Any]] = []

    try:
        cur = conn.execute("SELECT kind, entity_id, title, status, exact_keys, search_text, payload_json FROM entities")
        for kind, eid, title, status, exact_keys, search_text, payload_json in cur.fetchall():
            if needle not in search_text and not (query_tokens and query_tokens.issubset(_tokens(search_text))):
                continue
            item = {
                "kind": kind,
                "id": eid,
                "title": title,
                "status": status,
                "payload": json.loads(payload_json),
            }
            if kind == "stale_upstream":
                stale_upstream.append(item)
                continue
            if kind == "study" and status in ("draft", "planned", "running"):
                in_flight_studies.append(item)
                continue

            ek_tokens = _tokens(exact_keys)
            is_exact = (
                needle == eid.lower()
                or needle in exact_keys.split()
                or (bool(query_tokens) and query_tokens.issubset(ek_tokens))
            )
            if is_exact:
                exact_records.append(item)
            else:
                related_matches.append(item)
    finally:
        conn.close()

    return {
        "query": query,
        "exact_records": len(exact_records),
        "exact_hits": exact_records,
        "related_matches": related_matches,
        "in_flight_studies": in_flight_studies,
        "stale_upstream": stale_upstream,
        "index_path": used_path,
        "rebuilt": rebuilt,
    }
