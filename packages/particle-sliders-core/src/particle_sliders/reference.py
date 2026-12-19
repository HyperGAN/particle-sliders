"""Pinned particle-game reference excerpts; see provenance.json."""

import math

import torch

from torch import nn

from torch.nn import functional as F

_RP_GAN_LOSS = None
_PARTICLE_VIC = None


def _rp_gan_loss():
    """ParticleGAN develop ``GANLoss(logistic, rp)`` singleton."""
    global _RP_GAN_LOSS
    if _RP_GAN_LOSS is None:
        from hypergan.backend import relativistic_loss

        _RP_GAN_LOSS = relativistic_loss()
    return _RP_GAN_LOSS


def rp_d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Relativistic-pair logistic critic loss via ParticleGAN ``GANLoss``."""
    return _rp_gan_loss().d_loss(d_real, d_fake)


def rp_g_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
    """Relativistic-pair logistic generator loss via ParticleGAN ``GANLoss``."""
    return _rp_gan_loss().g_loss(d_fake, d_real)

class _SetBlock(nn.Module):
    """Pre-norm self-attention + SiLU FFN residual block (no posemb).

    Attention is handwritten matmul/softmax, not ``nn.MultiheadAttention``:
    the b_cap penalty backprops through D with ``create_graph=True`` and the
    memory-efficient SDPA backend has no double-backward formula
    (``_scaled_dot_product_efficient_attention_backward is not implemented``).
    Plain ops differentiate twice everywhere. At width 128 the sequence is
    tiny; flash buys nothing.
    """

    def __init__(self, width: int, n_heads: int, ffn_mult: float = 2.0) -> None:
        super().__init__()
        if width % n_heads != 0:
            raise ValueError(f"width {width} must split over {n_heads} heads")
        self.n_heads = int(n_heads)
        # The default float32 eps amplifies near-zero fresh-LoRA features by
        # thousands. A fixed eps also keeps cap double backward well scaled.
        self.norm1 = nn.RMSNorm(width, eps=1e-3)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.norm2 = nn.RMSNorm(width, eps=1e-3)
        hidden = max(1, int(round(width * ffn_mult)))
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width),
        )

    def forward(
        self, h: torch.Tensor, key_padding_mask: torch.Tensor | None
    ) -> torch.Tensor:
        bsz, seq, width = h.shape
        heads = self.n_heads
        dh = width // heads
        q, k, v = self.qkv(self.norm1(h)).chunk(3, dim=-1)
        q = q.view(bsz, seq, heads, dh).transpose(1, 2)
        k = k.view(bsz, seq, heads, dh).transpose(1, 2)
        v = v.view(bsz, seq, heads, dh).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (dh**0.5)
        if key_padding_mask is not None:
            scores = scores.masked_fill(
                key_padding_mask[:, None, None, :].bool(),
                torch.finfo(scores.dtype).min,
            )
        a = torch.softmax(scores.float(), dim=-1).to(dtype=h.dtype) @ v
        a = a.transpose(1, 2).reshape(bsz, seq, width)
        h = h + self.out(a)
        return h + self.ffn(self.norm2(h))

REFERENCE = dict(particles=128, z_dim=4, width=48, router_width=16,
    batch_size=64, g_lr=.0006, d_lr=.0009, particle_lr=.006,
    betas=(0., .999), vic_coeff=1., cap_coeff=1., cap_kappa=1., cap_every=4,
    ema=.995, noise_start=1., noise_decay_steps=8000, noise_floor=.03,
    target_std_floor=1e-4,
    # Paired-edit whitening: std of (target−neutral), then a scalar gain so
    # median per-row normalized edit RMS equals edit_rms_target. Noise starts
    # at edit_rms / edit_noise_ratio so initial edit/noise matches the metal
    # pilot (~0.28). Absolute-state whitening buried voice edits (~0.05).
    edit_rms_target=1., edit_noise_ratio=.28,
    # Sigma hold: the anneal stops at edit_rms * noise_hold_ratio. Per run, not a
    # constant: the paired critic stays balanced only while sigma is ~3-4x the
    # reachable residual (pop at 1.0 hold: ratio 3.7, flat d_loss 0.45; gender v2
    # at 1.0: ratio 1.9, d_loss eroding 0.45->0.18 with G grad norm 5->15).
    noise_hold_ratio=1.3,
    # Critic: 'sn_mlp' is the near-term default (spectral-norm residual MLP).
    # 'gmix' is the global-mix hybrid ablation (H→T·W then attend).
    # Legacy: 'mlp' thin head; 'mix' fat first layer; patch/bottleneck/…
    critic='mlp', critic_patch=64, critic_width=48, critic_layers=1, critic_heads=4,
    critic_tokens=8, critic_queries=4, critic_rank=64, critic_score_bound=8.0)

def mlp(inputs, outputs, width):
    layers = []
    for n in (inputs, width, width):
        layers.extend((nn.Linear(n, width), nn.LeakyReLU(.2)))
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers)

def bound_score(score, bound):
    """Keep relativistic logits in the softplus-sensitive band."""
    bound = float(bound)
    if bound <= 0:
        return score
    return bound * torch.tanh(score / bound)

def register_paired_error_norm(module, targets, neutrals=None):
    """Whiten by paired edit, not absolute target-state distribution.

    When ``neutrals`` is provided, per-coordinate scale is ``std(target−neutral)``,
    then a scalar gain pins median row edit RMS to ``edit_rms_target``. Sets
    ``module.noise_start = edit_rms / edit_noise_ratio``. Without neutrals,
    keeps legacy absolute-state whitening and ``noise_start = REFERENCE['noise_start']``.
    """
    if targets.ndim != 2 or len(targets) < 2 or not torch.isfinite(targets).all():
        raise ValueError('Expected finite training targets [rows, width]')
    floor = float(REFERENCE['target_std_floor'])
    if neutrals is None:
        scale = targets.std(0).clamp_min(floor)
        module.register_buffer('target_mean', targets.mean(0))
        module.register_buffer('target_std', scale)
        module.register_buffer('input_scale', scale.square().mean().sqrt())
        module.register_buffer('edit_rms', module.input_scale.detach().clone())
        module.noise_start = float(REFERENCE['noise_start'])
        module.normalization = 'absolute_target_per_coordinate_sample_std'
        return module
    if neutrals.shape != targets.shape or not torch.isfinite(neutrals).all():
        raise ValueError('Expected finite neutrals matching targets')
    edits = targets - neutrals
    scale = edits.std(0).clamp_min(floor)
    normed = edits / scale
    row_rms = normed.pow(2).mean(-1).sqrt()
    median_rms = row_rms.median().clamp_min(floor)
    gain = float(REFERENCE['edit_rms_target']) / float(median_rms)
    scale = scale / gain
    normed = edits / scale
    edit_rms = normed.pow(2).mean().sqrt().detach()
    module.register_buffer('target_mean', targets.mean(0))
    module.register_buffer('target_std', scale)
    module.register_buffer('edit_rms', edit_rms.to(dtype=torch.float32))
    module.register_buffer('input_scale', module.edit_rms.clone())
    ratio = float(REFERENCE['edit_noise_ratio'])
    module.noise_start = max(float(edit_rms) / ratio, float(REFERENCE['noise_floor']))
    module.normalization = 'paired_edit_per_coordinate_std_median_rms_gain'
    return module

class RoutedMLP(nn.Module):
    """Every input uses the same softmax route at train and inference time."""
    def __init__(self, inputs, outputs, z_dim=4, width=48, router_width=16):
        super().__init__()
        self.router = mlp(inputs, z_dim, router_width)
        self.net = mlp(inputs + z_dim, outputs, width)

    def forward(self, x, particles):
        q = self.router(x)
        weights = (q @ particles.T / math.sqrt(particles.shape[1])).softmax(-1)
        z = weights @ particles
        return self.net(torch.cat((x, z), dim=-1))

def particle_vic(z):
    """Particle VIC via ParticleGAN develop ``ParticleRegularizer`` (weight=1).

    Same target_std=1 / eps=1e-4 math as the historical pinned VICRegLikeLoss.
    """
    global _PARTICLE_VIC
    if _PARTICLE_VIC is None:
        from hypergan.backend import particle_regularizer

        _PARTICLE_VIC = particle_regularizer(weight=1.0, target_std=1.0, eps=1e-4)
    return _PARTICLE_VIC(z)

def noise_std(step, start=None, decay_steps=None, hold=None):
    """Geometric anneal from ``start`` to the floor, done at ``decay_steps``.

    The reference horizon is 8000. A training run passes its own step budget
    so the floor is reached when that run ends, not thousands of steps later.

    ``hold`` is the normalized residual scale (about 1). Once the curve would
    pass under it, sigma stays there. A start already at or below the hold
    is left on the geometric curve, so the hold never raises noise.
    """
    if step < 0:
        raise ValueError('Step must be nonnegative')
    start = float(REFERENCE['noise_start'] if start is None else start)
    floor = float(REFERENCE['noise_floor'])
    horizon = float(REFERENCE['noise_decay_steps'] if decay_steps is None else decay_steps)
    if start <= 0 or horizon <= 0 or floor <= 0:
        raise ValueError('noise start, floor, and decay horizon must be positive')
    t = min(step / horizon, 1.)
    sigma = start * (floor / start) ** t
    if hold is None:
        return sigma
    hold = float(hold)
    if hold <= 0:
        raise ValueError('noise hold must be positive')
    if start > hold:
        sigma = max(sigma, hold)
    return sigma

class GlobalMixErrorCritic(nn.Module):
    """Learned global mix before tokenizing, then attention (recommended hybrid).

    ``2048 → Linear(H, T·W) → T tokens → 1–2 attn blocks → mean+max pool →
    bounded score``. Every token is a mixture of the full hidden state, so
    token adjacency is learned rather than invented by patching.
    """

    def __init__(self, targets, *, tokens=None, width=None, layers=None, heads=None,
                 neutrals=None, score_bound=None):
        super().__init__()
        register_paired_error_norm(self, targets, neutrals)
        dim = int(targets.shape[1])
        tokens = int(8 if tokens is None else tokens)
        width = int(48 if width is None else width)
        layers = int(REFERENCE['critic_layers'] if layers is None else layers)
        heads = int(REFERENCE['critic_heads'] if heads is None else heads)
        if tokens < 1 or width < 1 or layers < 1:
            raise ValueError('tokens/width/layers must be positive')
        if width % heads != 0:
            raise ValueError(f'critic_width {width} must split over {heads} heads')
        self.tokens = tokens
        self.width = width
        self.mix = nn.Linear(dim, tokens * width)
        self.pos = nn.Parameter(torch.zeros(1, tokens, width))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([_SetBlock(width, heads) for _ in range(layers)])
        self.out_norm = nn.RMSNorm(width, eps=1e-3)
        self.head = nn.Linear(2 * width, 1)
        self.score_bound = float(
            REFERENCE.get('critic_score_bound') if score_bound is None else score_bound
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.normal_(self.mix.bias, std=0.02)

    def normalize(self, value):
        return (value - self.target_mean) / self.target_std

    def forward(self, coordinates):
        bsz = coordinates.shape[0]
        tokens = self.mix(coordinates).view(bsz, self.tokens, self.width) + self.pos
        for block in self.blocks:
            tokens = block(tokens, key_padding_mask=None)
        mean = self.out_norm(tokens.mean(dim=1))
        peak = self.out_norm(tokens.amax(dim=1))
        return bound_score(self.head(torch.cat((mean, peak), dim=-1)).squeeze(-1), self.score_bound)

class _FixedSpectralLinear(nn.Linear):
    """Linear layer with a FIXED, stateless spectral-norm slope budget.

    Stock ``nn.utils.spectral_norm`` keeps power-iteration vectors as
    buffers and updates them on every training-mode forward, which
    makes the layer's function depend on how many times it has been
    called. That breaks products that rely on the critic being a pure
    function of its parameters (anima's microbatch-parity contract:
    the same update split differently must give the same step). Here
    the iteration restarts from a deterministic seed vector stored at
    construction and runs to near-convergence on every forward, so
    the normalized weight is a deterministic function of the weight
    alone: ``W / sigma(W)`` with ``sigma`` the Rayleigh quotient of
    the converged pair, treated as a constant direction (no gradient
    through the iteration, exactly like stock spectral norm).
    """

    def __init__(self, in_features, out_features, *, power_iterations=20):
        super().__init__(in_features, out_features)
        generator = torch.Generator().manual_seed(in_features * 1000003 + out_features * 9176 + 11)
        seed = torch.randn(out_features, generator=generator)
        self.register_buffer("sn_seed", seed / seed.norm())
        self.power_iterations = int(power_iterations)

    def spectral_sigma(self):
        weight = self.weight.detach()
        u = self.sn_seed
        v = torch.zeros_like(self.weight[0])
        for _ in range(self.power_iterations):
            v = F.normalize(weight.t() @ u, dim=0)
            u = F.normalize(weight @ v, dim=0)
        return float(u @ (weight @ v))

    def forward(self, input):
        weight = self.weight
        with torch.no_grad():
            u = self.sn_seed
            v = torch.zeros_like(weight[0])
            for _ in range(self.power_iterations):
                v = F.normalize(weight.t() @ u, dim=0)
                u = F.normalize(weight @ v, dim=0)
        sigma = u @ (weight @ v)
        return F.linear(input, weight / sigma.clamp_min(1e-12), self.bias)

class JointPairErrorCritic(nn.Module):
    """Joint pair critic over a residual field: the 2026-12-09 winner.

    Stamp ``particle-joint2-r16-v1``. Port of the paired-toy classes
    ``PairedFormJointComparatorCritic`` (plain form, "joint2") and
    ``PairedFormJointMemVisCritic`` (memory form, "joint-memvis",
    P-v6) from the leaderboard lane's ``code/toy_paired_lb.py``.

    One spectral-normed encoder ``J`` (width 128, depth 2, GELU, fixed
    stateless spectral norm on every linear, law L20) sees a whole pair
    per position: ``[candidate, target, neutral]``. Per-position scores
    are MEAN-pooled. Never pool by flattening: a global view scored
    0.3786 (B-16).

    Plain form (``memory_dim == 0``), the antisymmetrized comparator::

        score = 0.5 * (mean_p J(c, t, n) - mean_p J(t, c, n))

    Two encoder passes with the inputs swapped. By construction the
    score is exactly 0 at ``candidate == target`` and odd under the pair
    swap. Do not replace the constructed zero with a learned one.

    Memory form (``memory_dim > 0``): the field is the augmented
    ``[y, m_hat]``; memory coordinates form their own positions and are
    ordinary positions in ONE single-pass mean::

        score = mean_p J(c, t, n)   over response AND memory positions

    Not antisymmetrized, no soft-min, no separate memory pool, no
    temperature. The asymmetry with the plain form is what the evidence
    settled (Batch 19: memvis paired 0.1038 / memory 0.0126 vs joint2
    0.1080); do not unify them. The critic must SEE memory (L16: a
    blind critic leaves memory at ~1.33).

    Residual interface: the product game hands the critic only the
    residual sample, so target and neutral are the zero field and per
    position ``J`` receives ``[x, 0, 0]`` (and ``[0, x, 0]`` for the
    swapped pass). The encoder keeps its full pair structure so the
    same weights serve pair-fed hosts (see ``particle_sliders.joint2``).

    The encoder runs twice per plain-form score, so both passes must
    see identical effective weights. ``_FixedSpectralLinear`` is
    stateless (power iteration restarts from a stored seed every call);
    stock ``spectral_norm`` drifts with call count and would break the
    exact antisymmetry (the bug core PR #649 fixed).
    """

    def __init__(self, targets, *, position_dim=None, width=None, depth=None,
                 memory_dim=0, neutrals=None, score_bound=None):
        super().__init__()
        register_paired_error_norm(self, targets, neutrals)
        dim = int(targets.shape[1])
        width = int(128 if width is None else width)
        depth = int(2 if depth is None else depth)
        if width < 1 or depth < 1:
            raise ValueError('width/depth must be positive')
        position_dim = int(64 if position_dim is None else position_dim)
        if position_dim < 1:
            raise ValueError('position_dim must be positive')
        # A field that does not split into position_dim chunks is one
        # position (small/toy fields keep working); never guess a split
        # that would scramble coordinates.
        self.position_dim = position_dim if dim % position_dim == 0 else dim
        self.positions = dim // self.position_dim
        memory_dim = int(memory_dim)
        if memory_dim < 0 or memory_dim > dim:
            raise ValueError('memory_dim must lie inside the field')
        if memory_dim and memory_dim % self.position_dim != 0:
            raise ValueError('memory_dim must cover whole positions')
        self.memory_dim = memory_dim
        self.memory_positions = memory_dim // self.position_dim if memory_dim else 0
        self.form = 'joint-memvis' if memory_dim else 'joint2'
        self.width = width
        self.depth = depth
        self.enc = joint_encoder(3 * self.position_dim, width, depth)
        self.score_bound = float(
            REFERENCE.get('critic_score_bound') if score_bound is None else score_bound
        )

    def normalize(self, value):
        return (value - self.target_mean) / self.target_std

    def _positions(self, value):
        if value.ndim == 3:
            if value.shape[-1] != self.position_dim:
                raise ValueError('position width does not match this critic')
            return value
        if value.ndim != 2 or value.shape[-1] % self.position_dim != 0:
            raise ValueError('expected a flat field splitting into positions')
        return value.view(value.shape[0], -1, self.position_dim)

    def _j(self, a, b):
        """Mean-pooled joint score of ordered pair (a, b) against a zero neutral."""
        a_pos = self._positions(a)
        b_pos = self._positions(b)
        neutral = torch.zeros_like(a_pos)
        return self.enc(torch.cat((a_pos, b_pos, neutral), dim=-1)).squeeze(-1).mean(dim=-1)

    def forward(self, coordinates):
        zero = torch.zeros_like(coordinates)
        if self.memory_dim:
            # joint-memvis: one pass, memory positions inside the same mean.
            return bound_score(self._j(coordinates, zero), self.score_bound)
        # joint2: antisymmetrized comparator, exact zero at x == 0.
        return bound_score(0.5 * (self._j(coordinates, zero) - self._j(zero, coordinates)),
                           self.score_bound)


def joint_encoder(inputs, width=128, depth=2):
    """Per-position joint encoder: fixed-SN MLP, ``depth`` GELU hidden layers."""
    layers = [_FixedSpectralLinear(inputs, width), nn.GELU()]
    for _ in range(depth - 1):
        layers += [_FixedSpectralLinear(width, width), nn.GELU()]
    layers.append(_FixedSpectralLinear(width, 1))
    return nn.Sequential(*layers)


class JointSoftMinPairErrorCritic(nn.Module):
    """RETIRED single-pass soft-min joint critic (stamp ``particle-joint-1600-v1``).

    Kept unchanged so checkpoints stamped ``particle-joint-1600-v1`` keep
    restoring with the construction they were trained with. It is no longer
    the winner: under ParticleGAN 0.17.0 the soft-min forms collapsed
    (Batch 18: joint-softmin 0.1421, joint-softmin-memvis 0.1414). New
    training uses :class:`JointPairErrorCritic`. Original docstring follows.

    Single joint pair critic over a residual field (leaderboard winner as of 2026-12-08).

    Port of the paired-toy winner (particle-sliders leaderboard lane,
    RECIPE.md "THE DEFAULT", 2026-12-08): the SINGLE-PASS joint critic
    with soft-min pooling — harness method
    ``pairform-archg-s015-default``, class
    ``PairedFormJointSoftMinCritic``, P-v7 paired_mse 0.1033. One
    spectral-normed encoder ``J`` sees a whole pair per position —
    ``[candidate, target, neutral]`` concatenated — and grades the
    match internally; per-position scores are pooled by soft-min
    (temperature 0.5, live weights). It is NOT the legacy two-pass
    scalar difference ``psi([cand, n]) - psi([target, n])``, NOT the
    antisymmetrized comparator, and NOT a global mix over the
    flattened field (the global view was catastrophic in the toy,
    0.3786, B-16: per-position resolution is load-bearing).

    Construction history, because the names mislead: RECIPE's prose
    calls P-v7 "antisymmetrized", but the class that produced 0.1033
    is single-pass. Batch 8 then tested the literal composition —
    antisymmetrized comparator with soft-min pooling — and it FAILED
    (0.1203 vs parents 0.1067/0.1033): soft-min stacks on the
    single-pass joint form, not on the comparator. The first core
    port (same day) implemented the comparator+softmin composition
    from the prose label; this class is the corrected construction,
    verified against the toy code. In the single-pass form the
    same-side reference (candidate = target) is learned, not
    constructed: ``score(0)`` is a learned constant, not an exact
    zero. The comparator with MEAN pooling (0.1067) remains a
    legitimate non-default variant, but it is not this critic.

    Residual-interface translation. The product game hands the critic
    only a residual sample: the real sample is common Gaussian noise
    and the fake sample is that same noise plus the normalized paired
    error. In residual coordinates the target is the zero field, and
    the neutral (the baseline both sides are measured from) is also
    the zero field, so per position ``J`` receives ``[x, 0, 0]``:

        score(x) = bound( softmin_pool( J([x, 0, 0]) ) )

    The target/neutral input slots are therefore constant in this
    interface — the pair was pre-collapsed into the residual by the
    host. The encoder keeps its full pair structure so the same class
    serves pair-fed hosts unchanged; what carries over to products is
    the winning machinery: per-position joint encoding, soft-min
    pooling, fixed slope budget, critic-visible memory.

    The slope budget is FIXED spectral norm on every encoder linear
    (law L20: learned/flexible slope budgets collapse — snscale
    0.3574, softband 0.2699 vs the fixed-SN class), in the stateless
    form of ``_FixedSpectralLinear`` so the critic stays a pure
    function of its parameters. The score bound is the same
    ``bound * tanh(score / bound)`` used by the gmix critic.

    Memory (P-v8, the Batch 8 memory default): when the field carries
    a trailing memory channel (``memory_dim`` > 0), those coordinates
    form their own positions and are scored by the same encoder and
    pooled in the SAME soft-min as the response positions — the
    softmin-memvis composition (paired 0.1037, memory 0.0087 vs
    P-v6's 0.0122). A critic-blind memory head is actively corrupted
    by the response gradient in the toy (memory_paired_mse 1.3337
    blind vs 0.0122 visible, B-11/L16).
    """

    def __init__(self, targets, *, position_dim=None, width=None, depth=None,
                 softmin_temp=0.5, memory_dim=0, neutrals=None, score_bound=None):
        super().__init__()
        register_paired_error_norm(self, targets, neutrals)
        dim = int(targets.shape[1])
        width = int(128 if width is None else width)
        depth = int(2 if depth is None else depth)
        if width < 1 or depth < 1:
            raise ValueError('width/depth must be positive')
        position_dim = int(64 if position_dim is None else position_dim)
        if position_dim < 1:
            raise ValueError('position_dim must be positive')
        # A field that does not split into position_dim chunks is one
        # position (small/toy fields keep working); never guess a split
        # that would scramble coordinates.
        self.position_dim = position_dim if dim % position_dim == 0 else dim
        self.positions = dim // self.position_dim
        memory_dim = int(memory_dim)
        if memory_dim < 0 or memory_dim > dim:
            raise ValueError('memory_dim must lie inside the field')
        if memory_dim and memory_dim % self.position_dim != 0:
            raise ValueError('memory_dim must cover whole positions')
        self.memory_dim = memory_dim
        self.memory_positions = memory_dim // self.position_dim if memory_dim else 0
        self.width = width
        self.depth = depth
        self.softmin_temp = float(softmin_temp)
        if self.softmin_temp <= 0:
            raise ValueError('softmin_temp must be positive')
        layers = [_FixedSpectralLinear(3 * self.position_dim, width), nn.GELU()]
        for _ in range(depth - 1):
            layers += [_FixedSpectralLinear(width, width), nn.GELU()]
        layers.append(_FixedSpectralLinear(width, 1))
        self.enc = nn.Sequential(*layers)
        self.score_bound = float(
            REFERENCE.get('critic_score_bound') if score_bound is None else score_bound
        )

    def normalize(self, value):
        return (value - self.target_mean) / self.target_std

    def _positions(self, value):
        if value.ndim == 3:
            if value.shape[-1] != self.position_dim:
                raise ValueError('position width does not match this critic')
            return value
        if value.ndim != 2 or value.shape[-1] % self.position_dim != 0:
            raise ValueError('expected a flat field splitting into positions')
        return value.view(value.shape[0], -1, self.position_dim)

    def _pool(self, scores):
        """Soft-min pooling over positions with LIVE weights (P-v7 form).

        The weights are the softmax of the current scores and stay in
        the graph — the single-pass form trains clean with live
        weights (Batch 7's numbers stand on them). Detached weights
        belong to the two-pass comparator form, whose retained graph
        cannot carry live weights; that composition FAILED in Batch 8
        (0.1203) and is not what ships here.
        """
        weights = torch.softmax(-scores / self.softmin_temp, dim=-1)
        return (weights * scores).sum(dim=-1)

    def _j(self, a, b):
        """Soft-min pooled joint score of ordered pair (a, b) per position."""
        a_pos = self._positions(a)
        b_pos = self._positions(b)
        neutral = torch.zeros_like(a_pos)
        x = torch.cat((a_pos, b_pos, neutral), dim=-1)
        return self._pool(self.enc(x).squeeze(-1))

    def forward(self, coordinates):
        # Single pass, exactly as crowned: J([x, 0, 0]) per position,
        # soft-min pooled. No antisymmetrization — Batch 8 showed
        # soft-min does not stack on the comparator form (0.1203 vs
        # 0.1033), so the same-side reference here is learned, not
        # constructed, and score(0) is a learned constant, not an
        # exact zero.
        zero = torch.zeros_like(coordinates)
        return bound_score(self._j(coordinates, zero), self.score_bound)
