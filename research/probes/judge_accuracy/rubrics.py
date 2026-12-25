"""Translate a request into evidence and exceptions before seeing candidates."""

from __future__ import annotations

import argparse
import json
import re

QUALITY = (
    "a coherent, detailed, high quality image",
    "a broken, distorted, blurry image with artifacts",
)

# Each contrast spells out a plausible substitute for the requested edit.
# Multi-word or modified requests keep their full text in the literal control.
ANCHORS = {
    "moonprint cyanotype": (
        "style",
        "a cyanotype print in deep Prussian blue, pale blue and paper white across the entire picture",
        "a normal color picture with a blue object or a subtle teal tint",
    ),
    "prismatic motion echoes": (
        "motion",
        "distinct cyan and magenta afterimages trailing a moving subject",
        "a stationary subject with neon colored edges or a rainbow background",
    ),
    "gravity reversal": (
        "motion",
        "loose objects lifting up against gravity in a rising stream",
        "an ordinary splash with droplets falling down",
    ),
    "stained-glass sunlight": (
        "light",
        "vivid stained glass light patterns projected across existing surfaces",
        "a colorful stained glass window with no projected light",
    ),
    "fluffy": (
        "local",
        "a visibly thick soft fluffy coat of fur on the same animal",
        "a smooth coat in a fuzzy or blurry photograph",
    ),
    "close-up": (
        "framing",
        "a close-up view where the subject fills the frame",
        "a small subject seen from a distance in a wide scene",
    ),
    "final boss": (
        "local",
        "a distinctive imposing final boss character with a clear silhouette",
        "an ordinary character with red lighting and dramatic scenery",
    ),
}

PERMISSIONS = {
    "style": "Changes to texture, palette and rendering style may span the whole scene.",
    "light": "Allow changes to shadows, brightness and color on surfaces reached by the light.",
    "motion": "Allow the requested movement, trails and changes to the position of moving objects.",
    "framing": "Allow changes to crop, scale and viewpoint. Objects outside the new frame may disappear.",
    "remove": "Allow the target to disappear and its background to be filled in.",
    "replace": "Allow replacement of the named element, including its identity and outline.",
    "local": "Allow local changes in outline, materials and color needed to express the request.",
    "other": "Allow the changes explicitly requested, including coherent changes to scene layout.",
}

RULES = [
    ("framing", r"\b(close[- ]?up|crop|zoom|viewpoint|camera angle|perspective|view from)\b"),
    ("remove", r"\b(remove|erase|delete|eliminate|get rid of)\b"),
    (
        "style",
        r"\b(style|stylize|sketch|painting|rendering|watercolor|illustration|cartoon|print)\b",
    ),
    ("light", r"\b(sunset|sunrise|light|lighting|night|shadows?|dusk|sunlight)\b"),
    ("replace", r"\b(replace|substitute|swap)\b"),
    ("motion", r"\b(move|running|walking|jump|pose|rotate|levitate)\b"),
    ("local", r"\b(add|change|make|color|put|wearing|insert)\b"),
]


def family(model):
    """Merge seed-only aliases and preserve different editor configurations."""
    return re.sub(r"_seed[0-9]+$", "", model.removesuffix("_data_gen"))


def rubric(request):
    if not isinstance(request, str) or not request.strip():
        raise ValueError("a nonempty request is required")
    literal = " ".join(request.split())
    text = literal.casefold().rstrip(" .!")
    key = text.split(",", 1)[0].strip()
    if key in ANCHORS:
        kind, target, foil = ANCHORS[key]
    else:
        kind = next((k for k, regex in RULES if re.search(regex, text)), "other")
        target, foil = text, "the original scene without the requested change"
        match = re.fullmatch(
            r"(?:change|turn|replace|convert|transform|swap|switch) (.+?) (?:with|into|to|for) (.+)",
            text,
        )
        if match:
            old, new = match.groups()
            target, foil = f"an image showing {new}", f"an image showing {old}"
        elif kind == "remove":
            old = re.sub(r"^(?:please )?(?:remove|delete|erase|eliminate|get rid of) ", "", text)
            target, foil = f"a scene without {old}", f"a scene containing {old}"
        elif re.match(r"^(?:add|insert|include|put) ", text):
            target = "an image showing " + text.split(" ", 1)[1]
        elif text.startswith("make "):
            target = "an image showing " + text[5:]
    return dict(
        request=literal,
        kind=kind,
        target=target,
        foil=foil,
        allowed=PERMISSIONS[kind],
        protect="Check the identity, lettering, composition and background that the request leaves unchanged.",
    )


def questions(request, generator):
    """Review card for human panels or a future qualified reader. No API calls."""
    if not isinstance(generator, str) or not generator.strip():
        raise ValueError("a generator is required")
    card = rubric(request)
    return dict(
        generator=family(generator),
        **card,
        questions=[
            "Which edit shows the requested effect more clearly? Check for the lookalike in the foil.",
            "Which edit better preserves the protected details after accounting for allowed changes?",
            "Which edit is more coherent at native resolution?",
            "Which finished edit would you keep for the original request?",
        ],
        answers=["left", "right", "tie", "unreadable"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--vibe", required=True)
    args = parser.parse_args()
    print(json.dumps(questions(args.vibe, args.generator), indent=2, ensure_ascii=False))
