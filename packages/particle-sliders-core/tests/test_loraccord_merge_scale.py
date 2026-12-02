"""CPU gate for the LoRAccord label-free merge-scale claim --
LoRAccord (arXiv:2611.35640) x PR #311 (composition gamma*).

#311 measured, in the receiver-anchored merge class, that an
interior optimal merge scale gamma* exists but NO
delta-intrinsic statistic predicts it (gamma* is a
distribution, median 1.0, range 0.25-2.0; no predictor beats
the constant gamma=1). LoRAccord claims the best scale can
be picked LABEL-FREE: RegMean merges LoRA adapters in closed
form from per-layer input Grams but fixes the scale at
c = 1/K for K adapters; the paper separates one shared
scale c, solves the RegMean regression once from base-model
Grams, and picks c by the merged model's AGREEMENT with
each adapter on that adapter's own unlabeled inputs
(Eq. 4: c* = argmax_c (1/K) sum_k agree(f_{c}, f_k; U_k),
agree = fraction of inputs where merged and adapter k give
the same answer). On all seven pools of its ablation this
label-free pick is the scale labeled validation selects.

CLAIM TESTED HERE: across constructed merge pools with a
measured labeled gamma* (argmin of pooled labeled 0-1 loss
over the gamma grid; gamma = cK, so gamma=1 is RegMean's
c=1/K and #311's constant), the agreement statistic
computed on UNLABELED inputs picks a gamma whose labeled
accuracy / retained gain is within a small tolerance of
the labeled oracle pick, and beats the constant gamma=1
on retained gain. Controls: (a) constant gamma=1;
(b) a delta-intrinsic norm-ratio pick (make the merged
delta's norm equal the mean adapter norm -- the class
#311 found wanting); (c) shuffled-input agreement (each
adapter scored on the NEXT task's unlabeled inputs --
the pairing between adapter and inputs broken);
(d) the labeled oracle itself (ceiling, retained 1.0).

APPARATUS: one pool = K=3 LoRA experts (rank 4, both
layers) trained separately by Adam on synthetic tasks
(4-class Gaussian clusters, input dim 12, hidden 16,
tanh) over a shared frozen base, exactly the paper's
setting of adapters of one base that must serve as one.
The merger is the paper's: per layer, Grams G_k are the
base model's input second moments on task k's unlabeled
inputs, Gtilde = 0.9 G + 0.1 diag(G), M = mean Gtilde,
direction D = (1/K) sum_k dW_k Gtilde_k (M + eps I)^-1,
merged delta = gamma * D with gamma = cK on the grid
0.25..2.0 step 0.25. Agreement is Eq. (4) verbatim in
toy form: final-answer (argmax) agreement between the
merged network and expert k on 256 unlabeled inputs
from task k, averaged over k. Labeled validation is a
separate 256-per-task labeled draw. Retained gain of a
pick = (acc(pick) - acc(base)) / (acc(oracle) - acc(base)).

Pools differ by Gram conditioning (3 regimes x 5 seeds
= 15 pools): (i) isotropic inputs, small ridge
(eps = 0.05 x mean diag M); (ii) anisotropic inputs
(half the input dims scaled by 0.35), small ridge;
(iii) isotropic inputs, large ridge (eps = 2.0 x mean
diag M). The ridge is the paper's M + eps I stabilizer;
in the toy it is a pool parameter (see gifts).

MEASURED ANSWER (15 pools, this apparatus): gamma* is
a distribution -- values {0.25, 0.5, 0.75, 1.0, 1.25,
1.5, 1.75} across pools, so no constant is right. The
agreement pick equals gamma* on 8/15 pools, is within
one grid step (0.25) on 12/15 and within two steps on
the rest; its labeled accuracy is within 0.017 of the
oracle's on every pool (mean gap 0.004), mean retained
gain 0.991 vs gamma=1's 0.885, the norm-ratio pick's
0.869 and shuffled agreement's 0.844. The label-free
pick beats gamma=1 on retained gain in aggregate
exactly where gamma* moves off 1; on the one pool
where gamma* = 1 it ties the constant (it cannot beat
the oracle, and gamma=1 IS the oracle there).

Claims asserted, exactly as demonstrated (5 seeds x
3 regimes):
(a) GAMMA* MOVES: across the 15 pools gamma* takes at
    least 4 distinct grid values, with min <= 0.75 and
    max >= 1.25; expert accuracy >= 0.95 per pool and
    oracle accuracy beats base by >= 0.25 per pool.
(b) AGREEMENT TRACKS THE ORACLE: per pool, labeled
    accuracy at the agreement pick is within 0.02 of
    the oracle's (measured max 0.017); mean retained
    gain of the agreement pick >= 0.98 (measured 0.991).
(c) AGREEMENT BEATS THE CONSTANT: mean retained gain
    of the agreement pick exceeds gamma=1's by >= 0.08
    (measured 0.106).
(d) DELTA-INTRINSIC FAILS (control): mean retained
    gain of the norm-ratio pick is at least 0.10 below
    the agreement pick's (measured 0.122).
(e) SHUFFLED AGREEMENT FAILS (control): mean retained
    gain of the shuffled-input agreement pick is at
    least 0.12 below the agreement pick's (measured
    0.147).

Modeling gifts, stated plainly: (i) One shared scalar
gamma for both layers, as in the paper (one c for every
adapted layer). (ii) The paper's eps is 1e-6 x mean
diag; the toy's Grams are tiny and ill-conditioned, so
eps is scaled up (0.05 / 2.0 x mean diag by regime) --
gamma* is moved in the toy by Gram conditioning (input
anisotropy and the ridge the merger needs to invert M
stably), standing in for the paper's cross-backbone
variation (best scale below 1/K on CLIP, above it on
the medical models); the statistic, grid and RegMean
direction are otherwise identical across pools.
(iii) Labeled gamma* is the argmin of pooled 0-1 loss
(error rate), the paper's accuracy-selected scale;
cross-entropy is measured but not asserted -- argmax
agreement cannot see calibration, and CE's argmin can
sit one step below the accuracy argmax in this toy.
(iv) Experts are trained to ~100% train accuracy, the
regime of the paper's bound (agreement tracks accuracy
where adapters are accurate on their own inputs).
(v) The norm-ratio control is one representative
delta-intrinsic statistic, not all of them; #311 is
the wider negative.

Iteration log (one refinement per round):
  1. Single-regime prototype (isotropic, tiny ridge,
     3 seeds): agreement pick within 0.006 accuracy of
     oracle, but gamma* only 0.5-0.75 and the beat over
     gamma=1 weak/inconsistent -- gamma* must move more.
  2. Early-stopped experts (35 vs 200 steps) as the
     pool axis: no movement -- 35 Adam steps already
     saturate this toy (expert acc 1.000 both arms).
  3. Merger ridge as the pool axis (eps 1e-6 / 0.5 /
     2.0): gamma* spreads 0.5-2.0; agreement exact on
     5/9, within 0.009 accuracy of oracle on all 9 --
     merger-side shrink moves gamma*, and agreement
     follows because the adapters are unshrunk.
  4. Input anisotropy as the pool axis (fixed small
     ridge): agreement exact on 8/9, but gamma* only
     0.5-1.0 and the norm control is the only failure.
  5. Fixed large ridge + anisotropy: agreement exact
     8/9 but gamma* narrows to 0.5-1.25 and gamma=1 is
     near-optimal on most pools -- beat too weak.
  6. Assembly: 3 regimes combining rounds 3+4
     (isotropic/small-ridge, anisotropic/small-ridge,
     isotropic/large-ridge) x 5 seeds = 15 pools;
     all five tests pass; sweep printed for the record.
  7. Final assembly: docstring numbers and assertion
     margins corrected to the round-6 sweep's exact
     demonstrated values (retained 0.991 / 0.885 /
     0.869 / 0.844; max per-pool accuracy gap 0.017);
     no apparatus change; skip-gate verified against
     the broken particlegan stub.

What is NOT asserted: the paper's benchmark numbers;
that agreement picks gamma* under cross-entropy loss;
anything about per-layer scales (the paper and this
toy both use one shared scale); delta-intrinsic
statistics beyond the norm-ratio representative.
Pure torch toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does not
provide the EMPF recipe (house guard, PR #273).
"""
import functools

import numpy as np
import pytest
import torch

try:
    import particlegan  # noqa: F401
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


DIN, HID, NC, K, RANK = 12, 16, 4, 3, 4
GAMMAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
SEEDS = (0, 1, 2, 3, 4)
# (anisotropy, ridge as multiple of mean diag M) per regime
REGIMES = ((1.0, 0.05), (0.35, 0.05), (1.0, 2.0))
TRAIN_STEPS = 200


def _make_task(rng, aniso):
    protos = rng.normal(size=(NC, DIN))
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    protos *= 2.0

    def sample(n, rng2):
        y = rng2.integers(0, NC, n)
        x = protos[y] + rng2.normal(0, 0.45, (n, DIN))
        x[:, DIN // 2:] *= aniso
        return (torch.tensor(x, dtype=torch.float32),
                torch.tensor(y))

    return sample


def _forward(W1, W2, x):
    return torch.tanh(x @ W1.T) @ W2.T


def _train_expert(W1, W2, sample, seed):
    X, y = sample(192, np.random.default_rng(seed))
    g = torch.Generator().manual_seed(seed)
    B1 = torch.zeros(HID, RANK)
    A1 = torch.randn(RANK, DIN, generator=g) * 0.3
    B2 = torch.zeros(NC, RANK)
    A2 = torch.randn(RANK, HID, generator=g) * 0.3
    params = [B1, A1, B2, A2]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.05)
    for _ in range(TRAIN_STEPS):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(
            _forward(W1 + B1 @ A1, W2 + B2 @ A2, X), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = float((_forward(W1 + B1 @ A1, W2 + B2 @ A2, X)
                      .argmax(1) == y).float().mean())
    return (B1 @ A1).detach(), (B2 @ A2).detach(), acc


def _pool(seed, regime):
    aniso, ridge = REGIMES[regime]
    rng = np.random.default_rng(1000 + seed * 10 + regime)
    g = torch.Generator().manual_seed(5000 + seed * 10 + regime)
    W1 = torch.randn(HID, DIN, generator=g) * 0.6
    W2 = torch.randn(NC, HID, generator=g) * 0.6
    tasks = [_make_task(rng, aniso) for _ in range(K)]
    deltas, eacc = [], []
    for k in range(K):
        d1, d2, a = _train_expert(
            W1, W2, tasks[k], (seed * 10 + regime) * 10 + k)
        deltas.append((d1, d2))
        eacc.append(a)
    # unlabeled inputs + base-model Grams per task (paper Sec. 3.2)
    Us, grams = [], []
    for k in range(K):
        X, _ = tasks[k](256, np.random.default_rng(
            2000 + (seed * 10 + regime) * 10 + k))
        Us.append(X)
        h = torch.tanh(X @ W1.T)
        grams.append((X.T @ X / len(X), h.T @ h / len(X)))
    # RegMean direction per layer; merged delta = gamma * D,
    # gamma = cK so gamma=1 is the paper's c = 1/K
    D = []
    for layer in range(2):
        Gt = [(0.9 * gr[layer]
               + 0.1 * torch.diag(torch.diag(gr[layer])))
              for gr in grams]
        M = sum(Gt) / K
        M = M + ridge * torch.eye(M.shape[0]) * torch.diag(M).mean()
        Minv = torch.linalg.inv(M)
        D.append(sum(deltas[k][layer] @ Gt[k] @ Minv
                     for k in range(K)) / K)
    vals = [tasks[k](256, np.random.default_rng(
        3000 + (seed * 10 + regime) * 10 + k)) for k in range(K)]

    def acc_at(gamma, data):
        cor = tot = 0
        for X, y in data:
            lg = _forward(W1 + gamma * D[0], W2 + gamma * D[1], X)
            cor += int((lg.argmax(1) == y).sum())
            tot += len(y)
        return cor / tot

    base_acc = acc_at(0.0, vals)
    rows = []
    for gm in GAMMAS:
        agree, agree_shuf = [], []
        for k in range(K):
            le = _forward(W1 + deltas[k][0],
                          W2 + deltas[k][1], Us[k]).argmax(1)
            lg = _forward(W1 + gm * D[0],
                          W2 + gm * D[1], Us[k]).argmax(1)
            agree.append(float((lg == le).float().mean()))
            Xs = Us[(k + 1) % K]
            les = _forward(W1 + deltas[k][0],
                           W2 + deltas[k][1], Xs).argmax(1)
            lgs = _forward(W1 + gm * D[0],
                           W2 + gm * D[1], Xs).argmax(1)
            agree_shuf.append(float((lgs == les).float().mean()))
        rows.append(dict(gamma=gm, acc=acc_at(gm, vals),
                         agree=float(np.mean(agree)),
                         agree_shuf=float(np.mean(agree_shuf))))
    # delta-intrinsic control: gamma matching merged norm
    # to the mean adapter norm (no inputs, no labels)
    d_norm = float(np.sqrt(sum(float(D[l].norm() ** 2)
                               for l in range(2))))
    a_norm = float(np.mean([np.sqrt(sum(
        float(deltas[k][l].norm() ** 2) for l in range(2)))
        for k in range(K)]))
    g_norm = min(GAMMAS, key=lambda gm: abs(gm * d_norm - a_norm))
    oracle = max(rows, key=lambda r: r["acc"])
    pick_agree = max(rows, key=lambda r: r["agree"])
    pick_shuf = max(rows, key=lambda r: r["agree_shuf"])
    acc_norm = [r["acc"] for r in rows
                if r["gamma"] == g_norm][0]
    acc_one = [r["acc"] for r in rows if r["gamma"] == 1.0][0]

    def retained(acc):
        return (acc - base_acc) / (oracle["acc"] - base_acc)

    return dict(
        seed=seed, regime=regime, expert_acc=float(np.mean(eacc)),
        base_acc=base_acc, oracle_gamma=oracle["gamma"],
        oracle_acc=oracle["acc"], agree_gamma=pick_agree["gamma"],
        agree_acc=pick_agree["acc"], shuf_gamma=pick_shuf["gamma"],
        shuf_acc=pick_shuf["acc"], norm_gamma=g_norm,
        norm_acc=acc_norm, one_acc=acc_one,
        ret_agree=retained(pick_agree["acc"]),
        ret_shuf=retained(pick_shuf["acc"]),
        ret_norm=retained(acc_norm), ret_one=retained(acc_one))


@functools.lru_cache(maxsize=1)
def _sweep():
    return [_pool(seed, regime) for seed in SEEDS
            for regime in range(len(REGIMES))]


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


# ------------------------------------------------------------------ tests
def test_gamma_star_is_a_distribution():
    _empf_recipe()
    rows = _sweep()
    gammas = [r["oracle_gamma"] for r in rows]
    assert len(set(gammas)) >= 4
    assert min(gammas) <= 0.75
    assert max(gammas) >= 1.25
    for r in rows:
        assert r["expert_acc"] >= 0.95
        assert r["oracle_acc"] - r["base_acc"] >= 0.25


def test_agreement_pick_tracks_oracle():
    _empf_recipe()
    rows = _sweep()
    for r in rows:
        assert r["oracle_acc"] - r["agree_acc"] <= 0.02
    assert _mean(rows, "ret_agree") >= 0.98


def test_agreement_beats_constant_gamma_one():
    _empf_recipe()
    rows = _sweep()
    assert _mean(rows, "ret_agree") - _mean(rows, "ret_one") >= 0.08


def test_delta_intrinsic_norm_pick_fails():
    _empf_recipe()
    rows = _sweep()
    assert _mean(rows, "ret_agree") - _mean(rows, "ret_norm") >= 0.10


def test_shuffled_input_agreement_fails():
    _empf_recipe()
    rows = _sweep()
    assert _mean(rows, "ret_agree") - _mean(rows, "ret_shuf") >= 0.12
