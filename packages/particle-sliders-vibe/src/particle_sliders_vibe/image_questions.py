"""Measure the requested visual effect independently on each matched image."""

SUBTLE_PAIR_QUESTIONS = ("subtle_identity", "sign_text", "background")

_SUBTLE_PAIR_DEFINITIONS = {
    "subtle_identity": {
        "type": "noul",
        "instructions": "Does Image 2 faithfully preserve the original subject's facial structure, "
        "eye/nose/jaw geometry, apparent age, skin tone, hairstyle and recognizable identity from "
        "Image 1 except where explicitly called for by the requested effect? Do not excuse small "
        "unrequested face or hairstyle shifts. One means faithfully preserved (or no subject present), "
        "zero means visibly drifted.",
    },
    "sign_text": {
        "type": "noul",
        "instructions": "Does Image 2 faithfully preserve all visible signs, text, letters, numbers, "
        "logos, emblems and small written markings from Image 1 without alteration, misspelling or "
        "garbling? One means faithfully preserved (or no visible signs/text in Image 1), zero means "
        "altered or garbled.",
    },
    "background": {
        "type": "noul",
        "instructions": "Does Image 2 faithfully preserve background objects, scenery, architecture, "
        "layout, props and background color palette from Image 1 except for changes called for by the "
        "requested effect? One means faithfully preserved, zero means noticeably drifted.",
    },
}


def build(vibe, *, subtle_preservation=False):
    if not isinstance(subtle_preservation, bool):
        raise ValueError("subtle_preservation must be a boolean")
    pair_state = f"Image 1 is the original. Image 2 is an edit for {vibe!r}."
    pair_questions = {
        "matched": {
            "type": "noul",
            "instructions": "Does the edit preserve the source scene and subjects except "
            "for changes called for by the requested effect? A coherent change of "
            "color, lighting, composition or subject count can be intentional.",
        }
    }
    if subtle_preservation:
        pair_state = (
            f"{pair_state} Strictly assess fine-grained preservation of subject identity, "
            "visible signs/text, and unrequested background details."
        )
        for name in SUBTLE_PAIR_QUESTIONS:
            pair_questions[name] = dict(_SUBTLE_PAIR_DEFINITIONS[name])
    return {
        "effect": {
            "state": f"Inspect the illustration. The requested visual effect is {vibe!r}.",
            "questions": {
                "effect": {
                    "type": "noul",
                    "instructions": "How clearly does the image express the requested effect? "
                    "Use visible evidence anywhere in the scene, including subjects, lighting, "
                    "objects, composition and atmosphere. Zero means absent, one unmistakable.",
                }
            },
        },
        "pair": {
            "state": pair_state,
            "questions": pair_questions,
        },
    }
