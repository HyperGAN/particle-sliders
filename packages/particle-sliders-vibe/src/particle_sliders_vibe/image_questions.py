"""Measure the requested visual effect independently on each matched image."""


def build(vibe):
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
            "state": f"Image 1 is the original. Image 2 is an edit for {vibe!r}.",
            "questions": {
                "matched": {
                    "type": "noul",
                    "instructions": "Does the edit preserve the source scene and subjects except "
                    "for changes called for by the requested effect? A coherent change of "
                    "color, lighting, composition or subject count can be intentional.",
                }
            },
        },
    }
