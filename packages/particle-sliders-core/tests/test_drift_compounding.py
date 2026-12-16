"""CPU gate for the claims of "Merging RL Experts: Skills
Add, Drifts Compound" (Ayed, Huttebraucker, Sana, Piovesan
& De Domenico, arXiv:2612.24751).

PARTIAL VERDICT, stated up front: this toy PROVES the
paper's concentration and sharedness claims and its
skills-add claim, and it REFUTES -- in this toy class --
the paper's two headline merging claims. Superadditive
drift does not reproduce (the measured ratio is 0.59-0.90,
subadditive on every seed), and Fisher-guided selective
reversion does not beat uniform scaling at equal
displacement (scaling wins on every seed), even though
Fisher-guided reversion does beat random-coordinate and
shuffled-sensitivity reversion controls. The docstring
below gives the paper's claims, the toy, the measured
shape, and the diagnosis; the assertions encode exactly
the demonstrated margins, negative legs included.

The paper's claims, in its own measured terms:

  (1) SKILLS ADD. Adding the updates of independently
      RL-trained experts (3-5 per setting, from Qwen3-4B /
      Qwen3-8B / Olmo 3 bases) largely preserves each
      expert's specialist accuracy (LLM-Fusion merged
      65.5% vs the experts' own mean 63.6%), while
      AVERAGING dilutes it (LLM-Fusion: +1.4 points over
      base for averaging vs +8.8 for addition).

  (2) DRIFT COMPOUNDS. Drift K(Delta) = E_x KL(base ||
      base+Delta) on general-domain prompts is
      SUPERADDITIVE: the merged drift exceeds the SUM of
      the individual drifts in all 13 pairwise merges and
      all 3 full merges (full-merge ratio 1.21-1.97x),
      even when the updates are nearly orthogonal in
      parameter space (Euclidean cross terms 1.3% of
      ||sum Delta||^2 on LLM-Fusion). Mechanism: to second
      order K ~= (1/2) Delta^T F Delta with F the base
      Fisher, so the interaction terms are FISHER-weighted
      inner products, not Euclidean ones.

  (3) DRIFT CONCENTRATES. Ranking coordinates by the
      diagonal Fisher f_c = F_cc, the coordinates carrying
      just 0.25% of the total squared-update mass account
      for 57-80% of the diagonal-estimated drift; in
      measured group-reversion, the most sensitive
      equal-mass group accounts for 54-63% of the total
      drift reduction.

  (4) THE SENSITIVE SET IS SHARED. The pooled sensitive
      set captures 81-91% (Telecom 4B) / 69-100% (8B) of
      each domain-specific sensitive set, ~30x the chance
      overlap.

  (5) SELECTIVE REVERSION BEATS SCALING. Reverting the
      top-f_c coordinates (budget eps ~= 3% of squared-
      update mass) to base values, keeping the rest at
      full strength, cuts measured drift by 60-80% and
      beats uniform scaling at EQUAL squared displacement
      (matched lambda = 1 - sqrt(eps)) whenever the
      concentration criterion R(eps) > 2 sqrt(eps) - eps
      holds (R = the share of diagonal-estimated drift
      inside the reverted set; at eps = 0.03 the criterion
      threshold is 0.316).

Toy operationalization, smallest faithful form. A
one-hidden-layer ReLU classifier (20 -> 96 -> 3) over a
12-cluster Gaussian mixture in R^20. The base is trained
on the general task (label = cluster home class,
home = cluster index mod 3, 10% label noise). Three
experts are fine-tuned from the base, each on its own
three clusters (one per home class), under the SAME
domain rule -- labels shifted +1 mod 3 -- so each expert
acquires a real, complete domain skill (base accuracy on
the shifted labels ~0.03-0.11; expert accuracy 1.000).
Drift is the mean KL(base || model) over held-out inputs
from three probe clusters no expert trained on. The
diagonal Fisher is estimated at the base from squared
per-sample gradients of -log p(y|x), y sampled from the
base's own predictive distribution on DOMAIN prompts
pooled across domains (the paper's estimator: selection
data is domain data, drift is measured elsewhere), with
per-domain Fishers for the sharedness leg.

Demonstrated shape asserted below (5 seeds, per-seed
assertions; ranges are the measured per-seed values from
the final pop-os run, see PR):

  * Base probe accuracy 0.920-0.937; every expert reaches
    1.000 on its own domain's shifted labels.
  * SKILLS ADD (paper claim 1 HOLDS): addition's
    per-domain skill retention (merged - base) /
    (expert - base) is 0.64-0.99, and addition's
    mean-domain accuracy beats averaging's by
    0.092-0.137 on every seed.
  * SUPERADDITIVITY FAILS (paper claim 2 REFUTED in this
    toy class): the full-merge drift ratio K(sum Delta) /
    sum K(Delta_i) is 0.586-0.904 -- subadditive on every
    seed; the mean pairwise ratio is 0.695-0.927. This is
    NOT for want of the paper's preconditions: the
    Euclidean cross-term share of ||sum Delta||^2 is
    -0.118...+0.119 (near-orthogonal updates, as on
    LLM-Fusion), and the diagonal-Fisher quadratic
    approximation PREDICTS near-additivity (predicted
    ratio 0.792-1.196). The measured drift is simply far
    outside the regime where either geometry governs:
    individual drifts are KL 4.4-14.7 and merged drift
    12.5-28.1, against the paper's 0.02-0.31 -- the toy's
    experts overturn the base's predictions wholesale, KL
    saturates, and saturation is subadditive.
  * CONCENTRATION HOLDS (claim 3): the top-f_c
    coordinates carrying eps = 2.9-3.0% of the squared-
    update mass hold 0.315-0.408 of the diagonal-estimated
    drift -- an order of magnitude above their mass share,
    though well below the paper's 57-80% at 0.25% mass,
    and straddling the claim-5 criterion threshold 0.316.
  * SHAREDNESS HOLDS (claim 4): each domain's top-3%-by-
    count sensitive set overlaps the pooled sensitive set
    by 0.261-0.638, against a chance level of 0.030
    (9-21x chance; the paper reports 69-100% capture at
    ~30x chance).
  * REVERSION: MIXED (claim 5 FAILS against scaling,
    holds against the coordinate controls). At eps = 3%:
    Fisher-guided reversion cuts measured drift by
    0.017-0.198, beating random-coordinate reversion
    (-0.039...0.060) and shuffled-sensitivity reversion
    (0.022-0.055) on 4 of 5 seeds and on mean margin
    (+0.093 / +0.066) -- the Fisher ranking carries real
    signal. But uniform scaling at equal squared
    displacement cuts drift by 0.209-0.288 and beats
    reversion on EVERY seed (by 0.056-0.271), the
    opposite of the paper. The toy sits at the paper's
    own criterion boundary (concentration 0.315-0.408 vs
    threshold 0.316), and outside the diagonal-quadratic
    regime the criterion's prediction does not survive:
    the drift that reversion must remove is dominated by
    higher-order terms the diagonal Fisher does not see.
    Skill after reversion is intact: reversion's
    mean-domain accuracy is within 0.012 of scaling's on
    every seed (reversion >= scaling - 0.02 asserted).

Modeling gifts, stated plainly: (i) The toy's experts
make WHOLESALE label flips (base ~0.03-0.11 -> expert
1.000 on shifted labels), where the paper's RL experts
make small updates to an already-capable model (drift KL
0.02-0.31). This is the load-bearing gift: claims 2 and 5
are near-quadratic-regime results in the paper, and the
toy cannot reach that regime while also giving experts a
complete, measurable skill -- gentler experts (fewer
steps, RL-style expected-reward ascent, home-label
refinement) were tried in the iteration rounds and either
kept drift saturating or destroyed the skills-add leg
(averaging beat addition). The negative legs are
therefore statements about THIS toy class (small dense
MLPs, full fine-tuning on disjoint regions), not about
the paper's LLM regime. (ii) All three domains use the
same +1 shift rule, the toy's analogue of the paper's
shared RL recipe; the class-pattern sharing this creates
is a world property, and the measured quantities are not
planted: nothing in the construction forces the drift
ratio, the concentration share, or the reversion margins.
(iii) Drift is measured on held-out clusters from the
same mixture (the paper measures on general prompts from
the same broad distribution as its experts' domains).
(iv) Three experts, three classes, one hidden layer:
nothing here speaks to scale, depth, or real text.

What is NOT asserted: the paper's exact numbers, anything
about real models, and any claim that superadditivity or
reversion-beats-scaling fails outside this toy class --
the PR's iteration log records the eight design rounds
that map where the toy class diverges from the paper's
regime. Pure torch toy on CPU, single-threaded, seeded.
Skips cleanly when the installed particlegan does not
provide the EMPF recipe (the house guard for this
paper-test family).
"""
import math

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
DT = torch.float64
DIN, HID, NC, NCLUST = 20, 96, 3, 12
DOM_CLUSTERS = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]  # one cluster per home class
PROBE_CLUSTERS = [9, 10, 11]                       # no expert trains here
EPS_BUDGET = 0.03                                  # reversion mass budget
FISH_PER_DOMAIN = 80                               # Fisher prompts per domain
SEEDS = (0, 1, 2, 3, 4)


def _make_world(seed):
    g = torch.Generator().manual_seed(1000 * seed + 11)
    centers = torch.randn(NCLUST, DIN, generator=g, dtype=DT)
    centers = centers / centers.norm(dim=1, keepdim=True) * 3.0
    shared = torch.randn(DIN, generator=g, dtype=DT)
    shared = shared / shared.norm() * 1.5
    return centers, shared


def _sample(gen, centers, shared, clusters, n, noise=0.55):
    cl = torch.tensor(clusters)
    idx = cl[torch.randint(0, len(clusters), (n,), generator=gen)]
    x = centers[idx] + shared.unsqueeze(0) \
        + noise * torch.randn(n, DIN, generator=gen, dtype=DT)
    return x, idx % NC


class _Net:
    def __init__(self, gen):
        self.W1 = (torch.randn(HID, DIN, generator=gen, dtype=DT)
                   * 0.5).requires_grad_(True)
        self.b1 = torch.zeros(HID, dtype=DT, requires_grad=True)
        self.W2 = (torch.randn(NC, HID, generator=gen, dtype=DT)
                   * 0.3).requires_grad_(True)
        self.b2 = torch.zeros(NC, dtype=DT, requires_grad=True)

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def logits(self, x):
        h = torch.relu(x @ self.W1.T + self.b1)
        return h @ self.W2.T + self.b2

    def flat(self):
        return torch.cat([p.detach().reshape(-1) for p in self.params()])

    def load_flat(self, v):
        i = 0
        for p in self.params():
            n = p.numel()
            p.data = v[i:i + n].reshape(p.shape).clone()
            i += n


def _fresh_net(flat):
    net = _Net(torch.Generator().manual_seed(0))
    net.load_flat(flat)
    for p in net.params():
        p.requires_grad_(True)
    return net


def _train(net, x, y, steps, lr, label_noise=0.0, seed=0):
    opt = torch.optim.Adam(net.params(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    yy = y.clone()
    if label_noise > 0:
        flip = torch.rand(len(y), generator=g) < label_noise
        yy[flip] = torch.randint(0, NC, (int(flip.sum()),), generator=g)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net.logits(x), yy)
        loss.backward()
        opt.step()
    return net


def _acc_flat(flat, x, y):
    net = _fresh_net(flat)
    with torch.no_grad():
        return float((net.logits(x).argmax(1) == y).float().mean())


def _kl_drift(base_flat, flat, x):
    def logp(v):
        net = _fresh_net(v)
        with torch.no_grad():
            return torch.log_softmax(net.logits(x), 1)
    lp0, lp1 = logp(base_flat), logp(flat)
    return float((lp0.exp() * (lp0 - lp1)).sum(1).mean())


def _fisher_diag(base_flat, xs, gen):
    """Diagonal Fisher at the base: mean squared per-sample
    gradient of -log p(y|x), y ~ base predictive distribution
    (the paper's estimator)."""
    net = _fresh_net(base_flat)
    acc_f = torch.zeros_like(base_flat)
    n_tot = 0
    for x in xs:
        with torch.no_grad():
            probs = torch.softmax(net.logits(x), 1)
        ys = torch.multinomial(probs, 1, generator=gen).squeeze(1)
        for i in range(len(x)):
            for p in net.params():
                p.grad = None
            loss = -torch.log_softmax(net.logits(x[i:i + 1]), 1)[0, ys[i]]
            loss.backward()
            gv = torch.cat([p.grad.reshape(-1) for p in net.params()])
            acc_f += gv * gv
            n_tot += 1
    return acc_f / n_tot


def _select_by_rank(rank_key, d2, budget_mass):
    """Longest prefix of coordinates ranked by rank_key whose
    squared-update mass stays within budget_mass."""
    order = torch.argsort(rank_key, descending=True)
    cum = torch.cumsum(d2[order], 0)
    k = max(int((cum <= budget_mass).sum()), 1)
    return order[:k]


def _run_seed(seed):
    centers, shared = _make_world(seed)
    gen = torch.Generator().manual_seed(2000 * seed + 7)

    gx, gy = _sample(gen, centers, shared, list(range(NCLUST)), 900)
    base = _Net(torch.Generator().manual_seed(3000 * seed + 1))
    _train(base, gx, gy, steps=250, lr=0.02, label_noise=0.10, seed=seed)
    base_flat = base.flat()
    px, py = _sample(gen, centers, shared, PROBE_CLUSTERS, 300)
    base_probe_acc = _acc_flat(base_flat, px, py)

    deltas, dom_data, exp_acc = [], [], []
    for di, cl in enumerate(DOM_CLUSTERS):
        dx, dy = _sample(gen, centers, shared, list(cl), 500)
        dy_shift = (dy + 1) % NC
        ex = _fresh_net(base_flat)
        _train(ex, dx, dy_shift, steps=200, lr=0.02, seed=seed * 10 + di)
        deltas.append(ex.flat() - base_flat)
        dom_data.append((dx, dy_shift))
        exp_acc.append(_acc_flat(ex.flat(), dx, dy_shift))
    D = sum(deltas)
    merged = base_flat + D
    averaged = base_flat + D / len(deltas)
    tot2 = float(D @ D)

    base_acc = [_acc_flat(base_flat, dx, dy) for dx, dy in dom_data]
    merged_acc = [_acc_flat(merged, dx, dy) for dx, dy in dom_data]
    avg_acc = [_acc_flat(averaged, dx, dy) for dx, dy in dom_data]
    retention = [(m - b) / (e - b)
                 for m, b, e in zip(merged_acc, base_acc, exp_acc)]

    k_each = [_kl_drift(base_flat, base_flat + d, px) for d in deltas]
    k_full = _kl_drift(base_flat, merged, px)
    ratio = k_full / sum(k_each)
    pair_ratios = []
    for i in range(len(deltas)):
        for j in range(i + 1, len(deltas)):
            pair_ratios.append(
                _kl_drift(base_flat, base_flat + deltas[i] + deltas[j], px)
                / (k_each[i] + k_each[j]))
    cross_share = (tot2 - sum(float(d @ d) for d in deltas)) / tot2

    # Fisher on domain prompts (selection data), drift on probe inputs
    f = _fisher_diag(base_flat, [dx[:FISH_PER_DOMAIN] for dx, _ in dom_data],
                     torch.Generator().manual_seed(4000 * seed + 3))
    d2 = D * D
    S = _select_by_rank(f, d2, EPS_BUDGET * tot2)
    conc = float((f[S] * d2[S]).sum()) / float((f * d2).sum())
    mass_S = float(d2[S].sum()) / tot2
    pred_ratio = float((f * d2).sum()) \
        / sum(float((f * d * d).sum()) for d in deltas)

    def reverted(sel):
        mask = torch.ones_like(D)
        mask[sel] = 0.0
        return base_flat + mask * D

    lam = 1 - math.sqrt(EPS_BUDGET)
    scaled = base_flat + lam * D
    gr = torch.Generator().manual_seed(5000 * seed + 5)
    perm = torch.randperm(len(D), generator=gr)
    # random-coordinate control: rank by a random permutation
    rand_order = perm
    cumr = torch.cumsum(d2[rand_order], 0)
    rand_sel = rand_order[:max(int((cumr <= EPS_BUDGET * tot2).sum()), 1)]
    shuf_sel = _select_by_rank(f[perm], d2, EPS_BUDGET * tot2)

    rev = reverted(S)
    k_rev = _kl_drift(base_flat, rev, px)
    k_scale = _kl_drift(base_flat, scaled, px)
    k_rand = _kl_drift(base_flat, reverted(rand_sel), px)
    k_shuf = _kl_drift(base_flat, reverted(shuf_sel), px)

    rev_acc = [_acc_flat(rev, dx, dy) for dx, dy in dom_data]
    scaled_acc = [_acc_flat(scaled, dx, dy) for dx, dy in dom_data]

    # sharedness: per-domain sensitive sets vs the pooled set (top 3% by count)
    ktop = max(1, int(0.03 * len(D)))
    pool_set = set(torch.argsort(f, descending=True)[:ktop].tolist())
    overlaps = []
    for di, (dx, _) in enumerate(dom_data):
        fi = _fisher_diag(base_flat, [dx[:FISH_PER_DOMAIN]],
                          torch.Generator().manual_seed(6000 * seed + di))
        si = set(torch.argsort(fi, descending=True)[:ktop].tolist())
        overlaps.append(len(si & pool_set) / ktop)

    return dict(
        base_probe_acc=base_probe_acc, exp_acc=exp_acc,
        retention=retention, merged_acc=merged_acc, avg_acc=avg_acc,
        k_each=k_each, k_full=k_full, ratio=ratio,
        pair_mean=sum(pair_ratios) / len(pair_ratios),
        cross_share=cross_share, pred_ratio=pred_ratio,
        conc=conc, mass_S=mass_S,
        red_rev=1 - k_rev / k_full, red_scale=1 - k_scale / k_full,
        red_rand=1 - k_rand / k_full, red_shuf=1 - k_shuf / k_full,
        rev_acc=rev_acc, scaled_acc=scaled_acc, overlaps=overlaps,
    )


_RESULTS = {}


def _results():
    if not _RESULTS:
        for seed in SEEDS:
            _RESULTS[seed] = _run_seed(seed)
    return _RESULTS


def test_drift_concentration_and_sharedness_hold_superadditivity_does_not():
    _empf_recipe()
    for seed, r in _results().items():
        # the world is a real task and the experts really learn it
        assert 0.90 <= r["base_probe_acc"] <= 0.96, (seed, r)
        assert min(r["exp_acc"]) >= 0.98, (seed, r)
        # claim 1 (HOLDS): skills add; averaging dilutes
        assert min(r["retention"]) >= 0.55, (seed, r)
        assert sum(r["merged_acc"]) / 3 >= sum(r["avg_acc"]) / 3 + 0.05, \
            (seed, r)
        # claim 2 (REFUTED here): drift is subadditive on every seed,
        # despite near-orthogonal updates and a diagonal-Fisher
        # prediction of near-additivity -- saturation, not geometry
        assert 0.50 <= r["ratio"] <= 0.95, (seed, r)
        assert r["pair_mean"] <= 0.95, (seed, r)
        assert abs(r["cross_share"]) <= 0.15, (seed, r)
        assert r["pred_ratio"] >= 0.75, (seed, r)
        assert r["pred_ratio"] >= r["ratio"] - 0.08, (seed, r)
        # claim 3 (HOLDS): drift concentrates in few sensitive coords
        assert r["conc"] >= 0.28, (seed, r)
        assert 0.025 <= r["mass_S"] <= 0.0305, (seed, r)
        # claim 4 (HOLDS): the sensitive set is shared across domains
        assert min(r["overlaps"]) >= 0.22, (seed, r)
        # claim 5 (FAILS vs scaling): uniform scaling at equal squared
        # displacement removes more measured drift than Fisher-guided
        # reversion on every seed; reversion itself never hurts
        assert r["red_scale"] >= r["red_rev"] + 0.04, (seed, r)
        assert r["red_rev"] >= -0.01, (seed, r)
        # ... and reversion keeps the merged skills scaling keeps
        assert sum(r["rev_acc"]) / 3 >= sum(r["scaled_acc"]) / 3 - 0.02, \
            (seed, r)


def test_reversion_beats_coordinate_controls_on_margin():
    _empf_recipe()
    rs = _results()
    # Fisher-guided reversion beats both coordinate controls on at
    # least 4 of 5 seeds and on the cross-seed mean margin: the
    # Fisher ranking carries real signal even where it loses to
    # uniform scaling.
    beats_rand = sum(1 for r in rs.values() if r["red_rev"] > r["red_rand"])
    beats_shuf = sum(1 for r in rs.values() if r["red_rev"] > r["red_shuf"])
    assert beats_rand >= 4, beats_rand
    assert beats_shuf >= 4, beats_shuf
    mean = lambda key: sum(r[key] for r in rs.values()) / len(rs)  # noqa: E731
    assert mean("red_rev") >= mean("red_rand") + 0.03
    assert mean("red_rev") >= mean("red_shuf") + 0.03
