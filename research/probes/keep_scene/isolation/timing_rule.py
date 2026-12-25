"""A small timing control for an already attached Anima Turbo slider.

Use with the native Anima runtime's transformer and routed mixer. Install for one
render at a time on an idle runtime. No additional model, prompts or forwards.
The timestep mapping assumes the same shift-3 time coordinate as Anima Turbo.
Do not use while the same runtime is shared across simultaneous requests.

Example after attaching a slider and setting its usual strength in the mixer

    from timing_rule import SEARCH_WINNER, WAIT_THREE, loader
    with loader(rt, adapter, SEARCH_WINNER) as applied:
        image = rt.render(prompt, seed, width=512, height=512, steps=10)
    assert tuple(applied) == SEARCH_WINNER.weights()

Pass the attached adapter object as adapter. On ten steps SEARCH_WINNER is
0 three times, 1.55 four times, 1.7 three times. WAIT_THREE is 0 three times,
then 1.7 seven times. Values multiply the user's existing strength. Exit the
context to restore the original behavior. Research code, no RAW file changes.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Profile:
    skip: int = 2
    body: float = 1.4
    end: float = 1.4
    shoulder: float = 0.0
    stop: int = 7

    def weights(self):
        if not 0 < self.skip < self.stop <= 10:
            raise ValueError("Invalid start or stop bin")
        if not all(isfinite(v) for v in (self.body, self.end, self.shoulder)):
            raise ValueError("Expected finite multipliers")
        return (
            (0.0,) * (self.skip - 1)
            + (self.shoulder,)
            + (self.body,) * (self.stop - self.skip)
            + (self.end,) * (10 - self.stop)
        )

    def name(self):
        return f"p{self.skip}-{self.body:g}-{self.end:g}-{self.shoulder:g}-{self.stop}"

    def apply(self, time):
        # Convert Anima Turbo's normalized, shifted noise level to the ten bins
        # learned at development. Do not count calls or depend on a scheduler loop.
        if not (0.0 <= time <= 1.0):
            raise ValueError("Expected a normalized Anima Turbo timestep in [0, 1]")
        frac = 1 - time / (3 - 2 * time)
        return self.weights()[max(0, min(9, int(10 * frac + 0.5)))]


SEARCH_WINNER = Profile(3, 1.55, 1.7)
WAIT_THREE = Profile(3, 1.7, 1.7)


@contextmanager
def loader(rt, net, profile=SEARCH_WINNER):
    """Scope the multiplier to this slider and log the applied schedule."""
    (key,) = [k for k, v in rt.mixer.adapters.items() if v is net]
    stack = []
    seen = []

    def start(module, args, kwargs):
        d = rt.mixer.strengths
        s = d[key]
        stack.append((d, s))
        t = kwargs["timestep"].reshape(-1)
        if t.numel() != 1:
            raise ValueError("Expected one shared timestep for the render")
        w = profile.apply(float(t[0]))
        d[key] = s * w
        seen.append(w)

    def end(*args):
        if stack:
            d, s = stack.pop()
            d[key] = s

    a = rt.transformer.register_forward_pre_hook(start, with_kwargs=True)
    try:
        b = rt.transformer.register_forward_hook(end, always_call=True)
        try:
            yield seen
        finally:
            b.remove()
    finally:
        a.remove()
        while stack:
            d, s = stack.pop()
            d[key] = s
