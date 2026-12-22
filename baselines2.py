"""Additional baselines requested in review: ranking-and-selection (successive halving and
racing), noisy Bayesian optimisation with a Gaussian process, and two learning-based
controllers (tabular Q-learning over knob flips and a REINFORCE policy over independent
Bernoulli knobs). All use the same World / Run interface as sdnloop, the same budget and
ship the configuration with the best posterior / sample mean among those tested."""
import numpy as np
import sdnloop as S


def _bits(c, n):
    return np.array([(c >> i) & 1 for i in range(n)], dtype=np.int8)


def _ship_mean(R):
    return R.out()


# ------------------------------------------------------------ ranking and selection
def p_successive_halving(w, budget, seed, par=(64, False)):
    """Successive halving: n0 candidates (random, or the twin's top n0 when twin=True), each
    round spends an equal share of the budget on the survivors, the better half survives."""
    n0, twin = par
    R = S.Run(w, seed)
    if twin and w.screen is not None:
        cand = [int(c) for c in S._twin_order(w, R.rng)[:n0]]
    else:
        cand = list({R.rand() for _ in range(4 * n0)})[:n0]
    rounds = max(1, int(np.ceil(np.log2(len(cand)))))
    per_round = budget // rounds
    while R.tests < budget and cand:
        reps = max(1, per_round // len(cand))
        for _ in range(reps):
            for c in cand:
                if R.tests < budget: R.test(c)
        if len(cand) > 1:
            cand = sorted(cand, key=lambda c: R.b[c].mu if c in R.b else -1, reverse=True)[:max(1, len(cand) // 2)]
        elif R.tests < budget:
            R.test(cand[0])
    return R.out()


def p_racing(w, budget, seed, par=(32, 2.0, False)):
    """Racing (Hoeffding-style elimination): candidates are tested round-robin and dropped once
    their upper bound falls below the best lower bound; c scales the confidence radius sigma/sqrt(n).
    When one candidate is left, new local variants of it enter the race."""
    n0, cr, twin = par
    R = S.Run(w, seed)
    if twin and w.screen is not None:
        alive = [int(c) for c in S._twin_order(w, R.rng)[:n0]]
    else:
        alive = list({R.rand() for _ in range(4 * n0)})[:n0]
    sg = w.sigma
    while R.tests < budget:
        for c in list(alive):
            if R.tests < budget: R.test(c)
        alive = [c for c in alive if c in R.b]
        if R.tests >= budget: break
        mu = {c: R.b[c].mu for c in alive}; n = {c: R.b[c].n for c in alive}
        lcb = max(mu[c] - cr * sg / np.sqrt(n[c]) for c in alive)
        alive = [c for c in alive if mu[c] + cr * sg / np.sqrt(n[c]) >= lcb]
        if len(alive) == 1:
            base = alive[0]
            alive += [R.mutate(base) for _ in range(4)]
    return R.out()


# ------------------------------------------------------------ Bayesian optimisation
def _gpbo_core(w, R, budget, ell, prior, Xa):
    n = w.n; N = 1 << n
    obs_c, obs_y = [], []
    draw = w.draw

    def test(c):
        y = draw(c, R.rng)
        if c not in R.b:
            R.b[c] = S.Belief(w.sigma)
            if w.U[c] > R.best_found: R.best_found, R.best_code = w.U[c], c
        R.b[c].update(y); R.tests += 1; obs_c.append(c); obs_y.append(y)

    R.b.clear(); R.tests = 0
    for _ in range(5): test(R.rand())
    gp_X = Xa
    if gp_X is None:
        cache = {}
        def row(c):
            if c not in cache: cache[c] = _bits(c, n).astype(np.float32)
            return cache[c]
    while R.tests < budget:
        y = np.array(obs_y); s2 = max(1e-4, float(np.var(y))) if len(y) > 2 else 0.01
        if gp_X is not None:
            cand = np.arange(N); Xs = gp_X
        else:
            inc = max(R.b, key=lambda c: R.b[c].mu)
            cs = set(int(c) for c in R.rng.integers(0, N, 2048)) | {inc ^ (1 << i) for i in range(n)} | set(obs_c)
            cand = np.array(sorted(cs)); Xs = np.stack([row(int(c)) for c in cand])
        # GP on unique tested configurations with averaged observations (noise / count)
        uc = sorted(set(obs_c)); pos = {c: i for i, c in enumerate(uc)}
        ysum = np.zeros(len(uc)); cnt = np.zeros(len(uc))
        for c, v in zip(obs_c, obs_y): ysum[pos[c]] += v; cnt[pos[c]] += 1
        ybar = ysum / cnt
        Xu = (gp_X[uc] if gp_X is not None else np.stack([row(c) for c in uc])).astype(np.float32)
        H = Xu.shape[1] - (Xu @ Xu.T + (1 - Xu) @ (1 - Xu).T)
        K = s2 * np.exp(-H / ell) + np.diag(w.sigma ** 2 / cnt)
        pr_u = prior[uc] if prior.size == N else np.full(len(uc), 0.5)
        try:
            L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(K + 1e-6 * np.eye(len(uc)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, ybar - pr_u))
        Hs = Xs.shape[1] - (Xs @ Xu.T + (1 - Xs) @ (1 - Xu).T)
        Ks = s2 * np.exp(-Hs / ell)
        pr_c = prior[cand] if prior.size == N else np.full(len(cand), 0.5)
        mu = pr_c + Ks @ alpha
        v = np.linalg.solve(L, Ks.T); sd = np.sqrt(np.maximum(s2 - (v * v).sum(0), 1e-9))
        # best posterior mean among tested configurations (noisy-EI plug-in)
        tested_mu = mu[np.searchsorted(cand, uc)] if gp_X is not None else None
        if tested_mu is None:
            idx = {int(c): i for i, c in enumerate(cand)}; tested_mu = np.array([mu[idx[c]] for c in uc])
        best = float(tested_mu.max())
        z = (mu - best) / sd
        from scipy.stats import norm
        ei = (mu - best) * norm.cdf(z) + sd * norm.pdf(z)
        c = int(cand[int(np.argmax(ei))])
        test(c)
        # the GP's own choice of what to ship: best posterior mean among tested
        R._gp_ship = uc[int(np.argmax(tested_mu))]
    o = R.out()
    ship = getattr(R, "_gp_ship", R.leader())
    o["shipped"] = w.U[ship] / w.ustar
    return o


def p_gpbo2(w, budget, seed, par=(2.0, False)):
    ell, twin = par
    R = S.Run(w, seed); n = w.n; N = 1 << n
    Xa = np.array([_bits(c, n) for c in range(N)], dtype=np.float32) if N <= 4096 else None
    prior = np.asarray(w.screen, float) if (twin and w.screen is not None) else np.full(N, 0.5)
    return _gpbo_core(w, R, budget, ell, prior, Xa)


# ------------------------------------------------------------ learning-based controllers
def p_qlearn(w, budget, seed, par=(0.2, 0.5)):
    """Tabular Q-learning over knob-flip actions (state = configuration, action = flip knob i),
    reward = measured utility of the configuration reached, epsilon-greedy, discount 0.5."""
    eps, lr = par
    R = S.Run(w, seed); n = w.n; Q = {}; gamma = 0.5
    s = R.rand(); R.test(s)
    def q(st): return Q.setdefault(st, np.full(n, 0.5))
    while R.tests < budget:
        a = int(R.rng.integers(n)) if R.rng.random() < eps else int(np.argmax(q(s)))
        s2 = s ^ (1 << a)
        R.test(s2); r = R.b[s2].mu  # posterior mean of s2 as the smoothed reward
        q(s)[a] += lr * (r + gamma * q(s2).max() - q(s)[a])
        s = s2
    return R.out()


def p_reinforce(w, budget, seed, par=(0.5, 5)):
    """REINFORCE over a factorised Bernoulli policy on the knobs: each batch samples `bs`
    configurations, rewards are centred by the batch mean, logits follow the policy gradient."""
    lr, bs = par
    R = S.Run(w, seed); n = w.n; th = np.zeros(n)
    while R.tests < budget:
        p = 1 / (1 + np.exp(-th)); batch = []
        for _ in range(bs):
            if R.tests >= budget: break
            x = (R.rng.random(n) < p).astype(int); c = int(sum(1 << i for i in np.flatnonzero(x)))
            y = w.draw(c, R.rng)
            if c not in R.b:
                R.b[c] = S.Belief(w.sigma)
                if w.U[c] > R.best_found: R.best_found, R.best_code = w.U[c], c
            R.b[c].update(y); R.tests += 1; batch.append((x, y))
        if not batch: break
        ys = np.array([y for _, y in batch]); base = ys.mean()
        g = sum((y - base) * (x - p) for x, y in batch) / len(batch)
        th += lr * g / max(1e-3, ys.std() + 1e-3)
    return R.out()


NEW = {
    "sh": (p_successive_halving, "sh"),
    "sh_twin": (lambda w, b, s, p: p_successive_halving(w, b, s, (p[0], True)), "sh"),
    "racing": (p_racing, "race"),
    "gpbo": (lambda w, b, s, p: p_gpbo2(w, b, s, (p, False)), "gp"),
    "gpbo_twin": (lambda w, b, s, p: p_gpbo2(w, b, s, (p, True)), "gp"),
    "qlearn": (p_qlearn, "q"),
    "reinforce": (p_reinforce, "rf"),
}
GRID = {"sh": [(16, False), (32, False), (64, False)],
        "race": [(16, 1.0, False), (16, 2.0, False), (32, 1.0, False), (32, 2.0, False)],
        "gp": [1.0, 2.0, 4.0],
        "q": [(0.1, 0.3), (0.2, 0.5), (0.4, 0.5)],
        "rf": [(0.5, 5), (1.0, 5), (1.0, 10)]}
