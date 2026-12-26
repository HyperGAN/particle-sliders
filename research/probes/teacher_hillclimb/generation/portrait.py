"""A separate, matched framing test. Each condition gets one OFF and three edits."""

import hashlib
import json

from ..archive import require

START = 200
SEED = 812000
PANELS = ("eye1", "eye2")
SHOTS = ("portrait", "macro")
FRAMING = ("head and shoulders portrait of", "extreme macro close-up of one eye of")
PEOPLE = (
    "an adult woman with freckles and auburn brows",
    "an adult man with short black hair and brown eyes",
    "an older woman with silver hair and gray eyes",
    "an adult man with curly hair and thick eyebrows",
    "an adult woman with black hair and long eyelashes",
    "an older man with pale brows and hazel eyes",
    "an adult woman with dark curls and brown eyes",
    "an older man with deep smile lines and blue eyes",
    "an adult man with freckles and dark eyelashes",
    "an adult woman with short blond hair and green eyes",
    "an older woman with dark arched brows and hazel eyes",
    "an adult man with silver brows and olive skin",
)
LIGHT = (
    "soft window light from the left",
    "diffuse studio lighting",
    "open shade on an overcast day",
    "early morning light from the right",
)
CUES = (
    "stained glass irises",
    "colored glass panes inside the iris, fine dark leading around the pupil",
    "the iris is a stained-glass mosaic of ruby, sapphire and gold with black seams",
)
N = 24


def indices(panel, shot):
    start = START + N * (2 * PANELS.index(panel) + SHOTS.index(shot))
    return range(start, start + N)


def parts(i):
    require(START <= i < START + 4 * N, "unknown portrait")
    group, pos = divmod(i - START, N)
    return group // 2, group % 2, pos


def seed(i):
    panel, _, pos = parts(i)
    return SEED + panel * N + pos


def prompt(i, effect, action):
    panel, shot, pos = parts(i)
    person = PEOPLE[6 * panel + pos // len(LIGHT)]
    detail = LIGHT[pos % len(LIGHT)]
    base = f"{FRAMING[shot]} {person}, eyes wide open, {detail}, detailed photograph"
    if effect == "off" and action == 0:
        return base
    require(PANELS[panel] == effect and action in range(len(CUES)), "unknown edit")
    return base + ", " + CUES[action]


def jobs():
    for panel in PANELS:
        for shot in SHOTS:
            for i in indices(panel, shot):
                yield i, "off", 0
                for k in range(len(CUES)):
                    yield i, panel, k


def lock():
    records = [[i, e, k, seed(i), prompt(i, e, k)] for i, e, k in jobs()]
    return {
        "renders": len(records),
        "neutral_scenes": 2 * N,
        "paired_seeds": [SEED, SEED + 2 * N - 1],
        "sha256": hashlib.sha256(json.dumps(records).encode()).hexdigest(),
    }
