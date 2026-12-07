"""CPU gate for the claims of "Bridging the Gap Between
Predictiveness and Steerability on Verifiable Tasks"
(Li, D'Antoni & Yu, arXiv:2612.06690).

The paper's claims, in its own measured terms:

  (1) On verifiable tasks, steering directions built from
      activation STATISTICS -- the mean difference between
      successful and failed outputs, and its whitened / PC
      variants -- are nearly ORTHOGONAL to the direction that
      actually improves reward: |cos(statistic, G)| <= 0.04
      across 14 model-task cells. Statistic directions gain
      at most ~3 points, lose about as often as they gain,
      and their potency is comparable to random directions'.

  (2) The reward-gradient direction G, estimated by the
      score-function estimator

          G = (1/N) sum_i A_i * Gamma_i,
          A_i     = completion reward minus per-prompt mean,
          Gamma_i = sum_t grad_{s_t} log p0(y_i)

      (one backward pass over a bank of sampled,
      verifier-scored completions), steers with LARGE gains:
      +13.9 points on average over 45 task-model pairs
      (+7.6 ... +30.7 in the direction study).

  (3) G recovers a median 50% of the gain of a rank-16 LoRA
      trained with the same RL recipe at the same layers;
      the best statistic direction recovers a median 7%.

  (4) Reversing G reverses the sign of the gain, and
      half-bank noise directions (G_a - G_b, the two halves
      of the bank estimating the same G) gain ~nothing: the
      estimator's signal, not its noise, is what steers.

  (5) First-order law: a direction's initial steering slope
      is predicted by its inner product with G (efficiency
      S(v) / S(G)); statistic directions' efficiency is
      <= 0.04 on verifiable tasks.

Toy operationalization, smallest faithful form. One frozen
Gaussian policy over a state representation s in R^32.
A prompt's state is

    s_q = C0 * u_c + d_q * u_b,      d_q ~ N(0, 3^2),

with (u_b, u_w, u_c) three axes of a seeded random
orthonormal basis: u_b is the BETWEEN-prompt (difficulty)
axis, u_w the WITHIN-prompt success axis, u_c a common
component every prompt shares. A completion is T = 4 tokens
a_t ~ N(s_q, 1.5^2 I); its mean token abar is the recorded
activation. The verifier is per-prompt: reward 1 iff
abar . u_w > tau_q with tau_q = 0.3 - d_q -- the threshold
is a property of the prompt (what the prompt asks for), and
it is EASIER exactly when the prompt's state sits high on
u_b. That correlation is the confound the paper identifies,
planted as a world property, not in any readout: pooled
over prompts, success selects high-d_q prompts, so the
mean-difference direction is dominated by u_b (component
~0.997), an axis the verifier's reward does not respond to
at all; within a prompt, success is selected only by the
completion's own noise along u_w, which is what the
advantage-weighted score function sees, because the
per-prompt advantage A_i demeans away everything the
prompt contributes.

ARMS, all from the same bank (160 prompts x 16 completions):
  * v_md  -- global mean difference of abar, success minus
             failure (the statistic harvest);
  * G     -- the score-function estimator above, with
             Gamma_i = T (abar_i - s_q) / 1.5^2 (the exact
             Gaussian score of this policy);
  * random unit direction (control);
  * -G (sign control, at G's strength);
  * G_a - G_b from a random half-split of each prompt's
    completions (noise control, at G's strength);
  * a rank-<=4 low-rank adapter DW (LoRA-style reference):
    projected gradient ascent on the SAME reward objective
    in its analytic expectation over the bank prompts --
    full-batch gradient step on E[R], SVD truncation to
    rank 4 and Frobenius projection to radius 0.6 after
    every step, 200 steps. (The rank-4 set {DW} is exactly
    what a rank-4 B A factorization spans; the toy trains
    DW directly so the reference is the converged adapter,
    not an artifact of a product parameterization's
    optimizer friction -- see iteration log in the PR.)

READOUTS. Steering edits s -> s + rho * v at unit-norm v.
rho is picked per direction on a DEV prompt split from
{0.2, ..., 1.0} (the paper's rho selection; the sign and
noise controls run at G's rho, matched edit norm). Gains
are expected-reward changes on 400 held-out prompts under
the analytic verifier probability Phi(((s + rho v).u_w -
tau_q) / sigma_m), sigma_m = 1.5 / sqrt(T) -- evaluation is
the population reward, so the only sampling noise in any
number is in the bank-estimated directions themselves.
Efficiency is the finite-difference slope at rho = 0.05,
held-out, relative to G's slope. Recovery share is an arm's
held-out gain divided by the adapter's held-out gain.

Demonstrated shape asserted below (5 seeds, per-seed
assertions; ranges are the measured per-seed values --
filled in from the final pop-os run, see PR):

  * Base success rate 0.403-0.472; G's cosine to the true
    within-prompt axis u_w is 0.928-0.977 -- the estimator
    finds the axis the reward responds to -- while v_md's
    component on the between-prompt axis is 0.996-0.998.
  * |cos(v_md, G)| = 0.017-0.071 across seeds (paper:
    <= 0.04; the toy's finite bank leaves a slightly larger
    residue on some seeds, asserted at 0.12).
  * G gains +0.120 ... +0.141 (paper +13.9 pts avg);
    v_md gains +0.005 ... +0.012 at its own dev-picked rho;
    a random direction gains +0.004 ... +0.052 (the same
    small-potency class as the statistic, as the paper
    finds); half-bank noise -0.004 ... +0.009; -G loses
    -0.113 ... -0.136, about what G gains.
  * First-order efficiency of v_md 0.045-0.080
    (paper <= 0.04; asserted at 0.12).
  * Adapter gain +0.164 ... +0.188 at a mean per-prompt
    edit norm of 1.12-1.18 (steering's is 1.0); G's
    recovery share 0.72-0.75 on every seed (paper median
    0.50 -- see gift (iii)); v_md's share 0.033-0.062
    (paper's best statistic: 0.07).

Modeling gifts, stated plainly: (i) The verifier responds
to exactly one axis and the policy is one Gaussian step, so
the true reward gradient is exactly u_w and G's recovery of
it is cleaner than on any real model; the toy tests the
BETWEEN/WITHIN decomposition -- which is the paper's
mechanism -- not estimator quality at scale. (ii) Gains are
evaluated in analytic expectation; real steering gains are
sampled and noisier, though identically signed in
expectation. (iii) The recovery share is budget-sensitive:
the adapter's Frobenius radius (0.6) gives it a mean
per-prompt edit norm of ~1.1 against steering's 1.0, and a
larger radius buys the adapter a larger share denominator;
the paper's 0.50 is a median over real recipes, the toy
asserts its own demonstrated band, not 0.50. (iv) The
whitened and PC statistic variants the paper also tests are
not separately armed here; the pooled mean difference is
the statistic the house harvest (fit_direction) is built
from, and it is the one armed. (v) One layer, one step, no
token structure: nothing here speaks to depth, sequence
position, or real text.

What is NOT asserted: the paper's exact numbers, anything
about real models, and any claim about statistic directions
on NON-verifiable tasks (the paper's own contrast case,
where statistics do better, is out of this toy's scope).
Pure torch toy on CPU, single-threaded, seeded. Skips
cleanly when the installed particlegan does not provide the
EMPF recipe (the house guard for this paper-test family).
"""
import pytest
import torch

try:
    particlegan = pytest.importorskip("particlegan")
except Exception:  # particlegan present but its import raises
    pytest.skip("particlegan unavailable", allow_module_level=True)
try:
    from particlegan import get_recipe  # noqa: E402
except Exception:  # a particlegan without the recipe API at all
    get_recipe = None


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _empf_recipe():
    if get_recipe is None:
        pytest.skip("installed particlegan has no recipe API")
    try:
        recipe = get_recipe("empf", loss="relativistic")
    except Exception:
        pytest.skip("installed particlegan has no empf recipe")
    if getattr(recipe, "effective_critic_formulation", None) != "empf":
        pytest.skip("installed particlegan default recipe is not empf")
    return recipe


# ------------------------------------------------------------------ world
D = 32
C0 = 2.0               # common component of every prompt state (along u_c)
SD_D = 3.0             # spread of the difficulty coordinate (along u_b)
GAMMA = 1.0            # verifier threshold sensitivity to difficulty
TAU0 = 0.3             # base verifier threshold
T = 4                  # tokens per completion
SIG_TOK = 1.5          # per-token policy noise
SIG_M = SIG_TOK / (T ** 0.5)   # noise of a completion's mean token
P_BANK, K = 160, 16    # bank prompts x completions per prompt
P_DEV, P_TEST = 200, 400
RHO_GRID = (0.2, 0.4, 0.6, 0.8, 1.0)
ADAPTER_RANK = 4
ADAPTER_RADIUS = 0.6
ADAPTER_STEPS = 200
ADAPTER_LR = 0.5
SEEDS = (0, 1, 2, 3, 4)


def _unit(v):
    return v / v.norm()


def _phi(z):
    return 0.5 * (1.0 + torch.erf(z / (2.0 ** 0.5)))


def _world(seed):
    g = torch.Generator().manual_seed(100 * seed + 1)
    Q, _ = torch.linalg.qr(
        torch.randn(D, D, generator=g, dtype=torch.float64))
    u_b, u_w, u_c = Q[:, 0], Q[:, 1], Q[:, 2]

    gp = torch.Generator().manual_seed(100 * seed + 2)

    def prompts(n):
        dq = torch.randn(n, generator=gp, dtype=torch.float64) * SD_D
        S = C0 * u_c.unsqueeze(0) + dq.unsqueeze(1) * u_b.unsqueeze(0)
        return S, TAU0 - GAMMA * dq

    S_bank, tau_bank = prompts(P_BANK)
    S_dev, tau_dev = prompts(P_DEV)
    S_test, tau_test = prompts(P_TEST)

    ge = torch.Generator().manual_seed(100 * seed + 3)
    eps = torch.randn(P_BANK, K, D, generator=ge,
                      dtype=torch.float64) * SIG_M
    abar = S_bank.unsqueeze(1) + eps
    R = (abar @ u_w > tau_bank.unsqueeze(1)).to(torch.float64)
    return u_b, u_w, u_c, (S_bank, tau_bank), (S_dev, tau_dev), \
        (S_test, tau_test), abar, eps, R


def _exp_reward(S, tau, u_w, shift):
    """Mean verifier pass probability; shift is (D,) or (n, D)."""
    return float(_phi(((S + shift) @ u_w - tau) / SIG_M).mean())


def _gain(S, tau, u_w, v, rho):
    return _exp_reward(S, tau, u_w, rho * v) - \
        _exp_reward(S, tau, u_w, torch.zeros(D, dtype=torch.float64))


def _pick_rho(S, tau, u_w, v):
    gains = [_gain(S, tau, u_w, v, r) for r in RHO_GRID]
    return RHO_GRID[max(range(len(gains)), key=lambda i: gains[i])]


def _train_adapter(S_bank, tau_bank, u_w):
    """Rank-<=4 adapter by projected gradient ascent on E[R]."""
    dW = torch.zeros(D, D, dtype=torch.float64)
    for _ in range(ADAPTER_STEPS):
        shift_w = (S_bank @ dW.T) @ u_w
        z = (S_bank @ u_w + shift_w - tau_bank) / SIG_M
        w = torch.exp(-0.5 * z * z) / ((2.0 * torch.pi) ** 0.5) / SIG_M
        grad = torch.outer(u_w, (w.unsqueeze(1) * S_bank).mean(0))
        dW = dW + ADAPTER_LR * grad
        U, sv, Vt = torch.linalg.svd(dW, full_matrices=False)
        sv = sv.clone()
        sv[ADAPTER_RANK:] = 0.0
        dW = (U * sv.unsqueeze(0)) @ Vt
        n = float(dW.norm())
        if n > ADAPTER_RADIUS:
            dW = dW * (ADAPTER_RADIUS / n)
    return dW


def _run_seed(seed):
    u_b, u_w, u_c, bank, dev, test, abar, eps, R = _world(seed)
    S_bank, tau_bank = bank
    S_dev, tau_dev = dev
    S_test, tau_test = test

    # statistic harvest: pooled mean difference of activations
    v_md = _unit(abar[R == 1].mean(0) - abar[R == 0].mean(0))

    # score-function reward gradient from the same bank
    Gamma = T * eps / (SIG_TOK ** 2)          # sum_t grad log p(a_t | s)
    A = R - R.mean(1, keepdim=True)           # per-prompt advantage
    G_hat = _unit((A.unsqueeze(2) * Gamma).mean(dim=(0, 1)))

    # controls
    gr = torch.Generator().manual_seed(100 * seed + 4)
    v_rand = _unit(torch.randn(D, generator=gr, dtype=torch.float64))
    gs = torch.Generator().manual_seed(100 * seed + 5)
    perm = torch.randperm(K, generator=gs)
    ia, ib = perm[: K // 2], perm[K // 2:]

    def ghat(cols):
        return _unit((A[:, cols].unsqueeze(2) * Gamma[:, cols]).mean(dim=(0, 1)))

    v_noise = _unit(ghat(ia) - ghat(ib))

    rho_G = _pick_rho(S_dev, tau_dev, u_w, G_hat)
    rho_md = _pick_rho(S_dev, tau_dev, u_w, v_md)

    g_G = _gain(S_test, tau_test, u_w, G_hat, rho_G)
    g_md = _gain(S_test, tau_test, u_w, v_md, rho_md)
    g_rand = _gain(S_test, tau_test, u_w, v_rand, rho_G)
    g_neg = _gain(S_test, tau_test, u_w, -G_hat, rho_G)
    g_noise = _gain(S_test, tau_test, u_w, v_noise, rho_G)

    def slope(v):
        return _gain(S_test, tau_test, u_w, v, 0.05) / 0.05

    eff_md = slope(v_md) / slope(G_hat)

    dW = _train_adapter(S_bank, tau_bank, u_w)
    shift_test = S_test @ dW.T
    base = _exp_reward(S_test, tau_test, u_w,
                       torch.zeros(D, dtype=torch.float64))
    g_lora = float(_phi(((S_test + shift_test) @ u_w - tau_test)
                        / SIG_M).mean()) - base
    edit_norm = float(shift_test.norm(dim=1).mean())

    return dict(
        base_rate=float(R.mean()),
        cos_G_w=float(G_hat @ u_w),
        md_b=float(v_md @ u_b),
        cos_md_G=float(v_md @ G_hat),
        rho_G=rho_G, rho_md=rho_md,
        g_G=g_G, g_md=g_md, g_rand=g_rand, g_neg=g_neg,
        g_noise=g_noise, eff_md=eff_md,
        g_lora=g_lora, edit_norm=edit_norm,
        share_G=g_G / g_lora, share_md=g_md / g_lora,
    )


def test_reward_gradient_steers_statistic_directions_do_not():
    _empf_recipe()
    for seed in SEEDS:
        r = _run_seed(seed)
        # the world is a real verifiable task: neither trivial nor hopeless
        assert 0.35 <= r["base_rate"] <= 0.60, (seed, r)
        # the estimator finds the axis the reward responds to, and the
        # statistic is carried by the between-prompt axis instead
        assert r["cos_G_w"] >= 0.90, (seed, r)
        assert r["md_b"] >= 0.95, (seed, r)
        assert abs(r["cos_md_G"]) <= 0.12, (seed, r)
        # steering: G gains large, the statistic ~nothing at its own
        # dev-picked strength, controls at G's strength behave as claimed
        assert 0.08 <= r["g_G"] <= 0.20, (seed, r)
        assert -0.035 <= r["g_md"] <= 0.035, (seed, r)
        assert r["g_G"] - r["g_md"] >= 0.07, (seed, r)
        assert abs(r["g_rand"]) <= 0.06, (seed, r)
        assert r["g_neg"] <= -0.07, (seed, r)
        assert abs(r["g_noise"]) <= 0.04, (seed, r)
        # first-order law: the statistic's efficiency is a small
        # fraction of G's (efficiency of G is 1 by construction)
        assert -0.02 <= r["eff_md"] <= 0.12, (seed, r)
        # recovery share vs the low-rank adapter reference
        assert r["g_lora"] >= r["g_G"] + 0.025, (seed, r)
        assert 0.55 <= r["share_G"] <= 0.90, (seed, r)
        assert r["share_md"] <= 0.15, (seed, r)
        assert r["share_G"] >= 4.0 * max(r["share_md"], 0.01), (seed, r)
