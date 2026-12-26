"""Build leakage groups from inputs only, before looking at preferences."""

from __future__ import annotations

import hashlib
import unicodedata


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip(".?! ")


def number(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def components(panels):
    """Join shared bytes across either role, plus normalized literal requests."""
    root = {uid: uid for uid in panels}
    seen = {}

    def parent(uid):
        while root[uid] != uid:
            root[uid] = root[root[uid]]
            uid = root[uid]
        return uid

    for uid, panel in sorted(panels.items()):
        # A native scene has a neutral prompt in addition to the requested vibe.
        prompt = panel.get("scene_hash") or normalized(panel["request"])
        linked = ["text:" + prompt, panel["off"]]
        linked.extend(edit["image"] for edit in panel["edits"].values())
        for key in linked:
            a = parent(uid)
            b = parent(seen.setdefault(key, uid))
            root[max(a, b)] = min(a, b)
    return {uid: parent(uid) for uid in panels}


def split(panels, corpus):
    if corpus == "native":
        seeds = sorted({case["seed"] for case in panels.values()})
        if len(seeds) != 16:
            raise ValueError("expected 16 render seeds")
        mapping = {uid: (str(p["seed"]), seeds.index(p["seed"]) % 4) for uid, p in panels.items()}
        for uid, group in components(panels).items():
            if mapping[uid] != mapping[group]:
                raise ValueError("native seed split would reuse an image or prompt")
        return mapping
    if corpus != "editreward":
        raise ValueError("unknown corpus")
    mapping = {}
    for uid, group in components(panels).items():
        reserve = number("judge-v1/" + group) % 3 == 0
        mapping[uid] = (group, -1 if reserve else number("inner-v1/" + group) % 5)
    return mapping
