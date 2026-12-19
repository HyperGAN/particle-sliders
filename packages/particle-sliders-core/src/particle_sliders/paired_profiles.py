"""One place to choose between the two paired stamps.

Products used to carry their own ``{joint2.PROFILE: ..., anima_v2.PROFILE: ...}``
tables, their own seeding scope, condition packing and "which backend does
this FULL resume on" rule. They now name a stamp and get the core objects back:

    profile = paired_profile(options.get("formulation", FRESH))
    with seeded(seed, devices):
        particles, net = profile.bank(device=device)
        critic = profile.critic(channels)
    game = profile.game(..., conditions=paired_conditions(rows), ...)

Every field is an existing class or function from ``joint2*`` / ``anima_v2*``;
the profile also verifies the release-specific geometry of portable RAWs.
FULL checkpoints remain bound to their original sources.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

import torch

from . import anima_v2, anima_v2_attachment, joint2, joint2_attachment
from ._release import PG_VERSION
from .anima_v2_game import AnimaV2Game
from .field_critic import seed_initialization_rng
from .joint2_game import Joint2Game

FRESH = joint2.PROFILE        # new training
ARCHIVED = anima_v2.PROFILE   # cycle28: loads and resumes, never trained fresh


@dataclass(frozen=True)
class PairedProfile:
    """A stamp and the core objects that build, train and restore it."""
    name: str
    module: ModuleType       # constants, geometry(), shared_particles(), initialize_fresh()
    attachment: ModuleType   # PairedFieldRows, NativeConstruction, open_native_training, paired_native_game
    adapter: type            # native attention adapter (one bank, hooked projections)
    projection: type         # residual on a host projection, for mixer-managed hosts
    branch: type             # bare (inputs, outputs) branch
    game: type

    @property
    def shared_net(self):
        return self.module is joint2

    def geometry(self, *, pg_version=PG_VERSION):
        return self.module.geometry(pg_version=pg_version)

    def matches_raw_geometry(self, geometry, *, pg_version=...):
        """Match a complete RAW stamp. Some older file formats omit the release."""
        versions = self.module.PG_RAW_VERSIONS
        if pg_version is not ...:
            return pg_version in versions and geometry == self.geometry(pg_version=pg_version)
        return any(geometry == self.geometry(pg_version=v) for v in versions)

    def critic(self, channels, *, channel_axis=1):
        if self.shared_net:
            return joint2.critic(channels, channel_axis=channel_axis)
        return anima_v2.PairedFormCritic(channels, channel_axis=channel_axis)

    def bank(self, *, device=None):
        """``(particles, net)``, drawn in that order; ``net`` is None for cycle28."""
        particles = self.module.shared_particles(device=device)
        return particles, joint2.shared_net(device=device) if self.shared_net else None

    def new_branch(self, inputs, outputs, net=None):
        if self.shared_net != (net is not None):
            raise ValueError(f"{self.name} branches {'need' if self.shared_net else 'take no'} shared net")
        return self.branch(inputs, outputs, *((net,) if self.shared_net else ()))


PROFILES = {
    FRESH: PairedProfile(FRESH, joint2, joint2_attachment, joint2_attachment.SharedNetAttentionAdapter,
                         joint2.SharedNetProjection, joint2.SharedNetBranch, Joint2Game),
    ARCHIVED: PairedProfile(ARCHIVED, anima_v2, anima_v2_attachment, anima_v2_attachment.Cycle28AttentionAdapter,
                            anima_v2.Cycle28Projection, anima_v2.Cycle28Branch, AnimaV2Game),
}


def paired_profile(name=FRESH):
    try:
        return PROFILES[name]
    except (KeyError, TypeError):
        raise ValueError(f"Unknown paired formulation {name!r}; expected one of {sorted(PROFILES)}") from None


def paired_conditions(rows, *, channel_axis=1):
    """Pack every row's frozen ``(target, neutral)`` into the PG condition matrix, row order kept."""
    rows = tuple(rows)
    if not rows:
        raise ValueError("Expected at least one paired row")
    return anima_v2.pair_condition(torch.cat([row.target for row in rows]),
                                   torch.cat([row.neutral for row in rows]), channel_axis=channel_axis)


@contextmanager
def seeded(seed, devices=()):
    """Seed CPU and the listed CUDA devices inside a forked RNG scope; the caller's streams resume after."""
    devices = list(devices)
    with torch.random.fork_rng(devices=devices):
        seed_initialization_rng(seed, devices)
        yield


def resume_backend(backends, options, resume=None):
    """Backend name for a paired train or resume.

    ``backends`` maps stamp -> backend name. A fresh run takes
    ``options["formulation"]`` (default the winner). A FULL resumes on the
    backend recorded in it unless ``formulation`` is given explicitly; the FULL's
    own signature check then rejects a mismatch.
    """
    name = backends[paired_profile(options.get("formulation", FRESH)).name]
    if resume is not None and "formulation" not in options:
        if not isinstance(resume, dict):
            from .lifecycle import read_packet
            resume = read_packet(resume)
        saved = resume["manifest"]["config"]["backend"]
        if saved in backends.values():
            name = saved
    return name
