"""Analyses added in the first review round (replay-based, on the stored banks and landscapes).
  weights   - sensitivity of the policy ranking to the utility weights (both testbeds; the
              twin is recomputed with the same weights)
  loopparams- sensitivity of the loop to its own parameters (leaders, ideas per round, prior,
              variant radius), plain and cross-validated replay on the small testbed
  structq   - value of testing against twin fidelity with structured (not random) twin errors
  drift     - pass drift: replay with the interrupted fourth pass excluded and with de-trended passes
  holm      - Holm-corrected paired comparisons with the loop (cross-validated replay, Zoo)
  restart   - a change of traffic regime mid-run: no restart, restart on a detector, oracle restart
  scale     - CPU time, memory and tests to converge against the number of knobs
Usage: python3 review_analyses.py <section>"""
import json, sys, math, time, itertools, tracemalloc, numpy as np
import worlds as W, sdnloop as S, experiments as X

TH = json.load(open("results/tuned.json"))["high"]
CORE = ["loop", "ucb_screen", "measure_once", "twin_only", "twin_validate", "hill", "eps", "thompson", "loop_blind"]


def par_of(pol, tuned=TH):
    fn, g = X.POLICIES[pol]; p = X.parse(tuned.get(pol)) if g else None
    return fn, (tuple(p) if isinstance(p, list) else p)


def pm(v):
    v = np.asarray(v, float); return [100 * float(v.mean()), 100 * 1.96 * float(v.std(ddof=1)) / math.sqrt(len(v)) if len(v) > 1 else 0.0]


def save(name, obj):
    json.dump(obj, open(f"results/{name}.json", "w"), indent=1)


def records(path):
    return [json.loads(l) for l in open(path)]


def passes_from(recs, wt, detrend=False, drop=()):
    P = {}
    for r in recs:
        if r["pass"] in drop: continue
        u = wt[0] * r["T"] + wt[1] * r["L"] + wt[2] * r["E"]
        P.setdefault(r["pass"], {}).setdefault(W.code_of(r["x"]), []).append(u)
    if detrend:
        gm = np.mean([u for q in P for c in P[q] for u in P[q][c]])
        for q in P:
            m = np.mean([u for c in P[q] for u in P[q][c]])
            for c in P[q]: P[q][c] = [u - m + gm for u in P[q][c]]
    return P


def split_world(P, a, b, V):
    n = 1 << W.NF_TB
    dr = [np.array([u for q in a for u in P[q][c]]) for c in range(n)]
    sc = np.array([np.mean([u for q in b for u in P[q][c]]) for c in range(n)])
    sd = float(np.sqrt(np.mean([s.var(ddof=1) for s in dr])))
    return S.World(sc, lambda c, rng, dr=dr: float(dr[c][rng.integers(len(dr[c]))]), sd, V, "split")


def full_world(P, V):
    qs = sorted(P); return split_world(P, qs, qs, V)


def run_pols(w, pols, budget, runs, seed0):
    out = {}
    for p in pols:
        fn, par = par_of(p); n = 1 if p == "twin_only" else runs
        out[p] = [fn(w, budget, seed0 + s, par)["shipped"] for s in range(n)]
    return out


def cv_splits(npass):
    k = 3 if npass == 5 else 2
    return [(list(a), [q for q in range(npass) if q not in a]) for a in itertools.combinations(range(npass), k)]


# ------------------------------------------------------------------ weights
def twin_for(kind, wt):
    if kind == "small":
        import testbed as tb, twin_testbed as tt
        tb.WEIGHTS.update(dict(zip("TLE", wt))); P = tt.all_predictions(); tb.WEIGHTS.update({"T": .55, "L": .25, "E": .20})
        V = np.zeros(1 << W.NF_TB)
        for c in range(1 << W.NF_TB):
            V[c] = P[int("".join(str((c >> i) & 1) for i in range(W.NF_TB)), 2)]
        return V
    import bigbed as B, twin_big as tg
    B.WEIGHTS.update(dict(zip("TLE", wt)))
    V = np.array([tg.predict([(c >> i) & 1 for i in range(B.NF)]) for c in range(1 << B.NF)])
    B.WEIGHTS.update({"T": .55, "L": .25, "E": .20}); return V


WSETS = {"base (0.55,0.25,0.20)": (0.55, 0.25, 0.20), "throughput (0.80,0.10,0.10)": (0.80, 0.10, 0.10),
         "delay (0.30,0.60,0.10)": (0.30, 0.60, 0.10), "energy (0.40,0.20,0.40)": (0.40, 0.20, 0.40),
         "equal (1/3,1/3,1/3)": (1 / 3, 1 / 3, 1 / 3), "no energy (0.70,0.30,0)": (0.70, 0.30, 0.0)}


def sec_weights(runs=100, runs_cv=40):
    out = {}
    for kind, path in (("small", "data/bank.jsonl"), ("geant", "data/big_bank.jsonl")):
        R = records(path); out[kind] = {}
        for lab, wt in WSETS.items():
            V = twin_for(kind, wt); P = passes_from(R, wt)
            w = full_world(P, V)
            plain = {p: pm(v)[0] for p, v in run_pols(w, CORE, 300, runs, 100000).items()}
            per = {}
            for a, b in cv_splits(len(P)):
                for p, v in run_pols(split_world(P, a, b, V), CORE, 300, runs_cv, 200000).items():
                    per.setdefault(p, []).append(100 * float(np.mean(v)))
            cv = {p: float(np.mean(m)) for p, m in per.items()}
            U = w.U; tw = int(np.argmax(V)); rk = int((U > U[tw]).sum()) + 1
            from scipy.stats import spearmanr
            out[kind][lab] = {"plain": plain, "cv": cv, "cv_diff_loop": {p: float(np.mean(np.array(per[p]) - np.array(per["loop"]))) for p in per},
                              "sdU": float(U.std()), "rho_twin": float(spearmanr(U, V)[0]), "twin_best_rank": rk,
                              "argmax": int(np.argmax(U))}
            print(kind, lab, "plain", {p: round(v, 1) for p, v in plain.items()}, "cv", {p: round(v, 1) for p, v in cv.items()}, flush=True)
    save("weights", out)


# ------------------------------------------------------------------ loop parameters
def sec_loopparams(runs=150, runs_cv=40):
    R = records("data/bank.jsonl"); P = passes_from(R, (0.55, 0.25, 0.20)); V = W.testbed_twin()
    wf = full_world(P, V); spl = cv_splits(5)
    variants = {"default (3 leaders, 5 ideas, prior 0.5/0.08, r<=2)": {}}
    for v in (1, 2, 5): variants[f"leaders re-tested per round = {v}"] = {"n_top": v}
    for v in (2, 10, 20): variants[f"ideas per round = {v}"] = {"ideas": v}
    for v in (1, 3): variants[f"variant radius r <= {v}"] = {"r_max": v}
    priors = {"prior mean 0.3": (0.3, 0.08), "prior mean 0.7": (0.7, 0.08), "prior var 0.02": (0.5, 0.02), "prior var 0.32": (0.5, 0.32)}
    out = {}

    def go(lab, kw, prior=(0.5, 0.08)):
        S.PRIOR_MU, S.PRIOR_VAR = prior
        a = [S.loop(wf, 300, 100000 + s, **kw)["shipped"] for s in range(runs)]
        cv = []
        for x, y in spl:
            w = split_world(P, x, y, V); cv.append(100 * float(np.mean([S.loop(w, 300, 200000 + s, **kw)["shipped"] for s in range(runs_cv)])))
        S.PRIOR_MU, S.PRIOR_VAR = 0.5, 0.08
        out[lab] = {"plain": pm(a), "cv": float(np.mean(cv)), "cv_splits": cv}
        print(lab, round(pm(a)[0], 2), round(np.mean(cv), 2), flush=True)

    for lab, kw in variants.items(): go(lab, kw)
    for lab, pr in priors.items(): go(lab, {}, pr)
    save("loopparams", out)


# ------------------------------------------------------------------ structured twin error
def sec_structq(runs=16):
    """Twin errors with structure: (i) a systematic error along one knob (the twin misjudges one
    mechanism, e.g. sleeping a link) plus random error, (ii) errors correlated between neighbouring
    configurations (smooth in Hamming distance), (iii) a twin that is right on average but compresses
    the top of the landscape (rank-preserving except among the best 5 %). Each scaled to q*sd(U)."""
    tuned = json.load(open("results/tuned.json"))["mid"]; _, ev = X.zoo_split(); out = {}
    pols = ("twin_only", "twin_validate", "loop", "measure_once", "ucb_screen")
    for kind in ("knob", "smooth", "top"):
        out[kind] = {}
        for q in (0.25, 0.5, 1.0):
            res = {p: [] for p in pols}
            for i, fn in enumerate(ev):
                w = W.zoo_world(fn, X.NOISE["mid"]); rng = np.random.default_rng(4242 + i); n = w.n; N = w.U.size
                bits = ((np.arange(N)[:, None] >> np.arange(n)) & 1).astype(float)
                if kind == "knob":
                    k = rng.integers(n); e = 0.8 * (bits[:, k] - bits[:, k].mean()) / bits[:, k].std() + 0.6 * rng.normal(0, 1, N)
                elif kind == "smooth":
                    coef = rng.normal(0, 1, n); pair = rng.normal(0, 1, (n, n)) * (rng.random((n, n)) < 0.15)
                    e = bits @ coef + np.einsum("ci,ij,cj->c", bits, pair, bits)
                else:
                    r = np.argsort(np.argsort(-w.U)); top = r < 0.05 * N
                    e = np.zeros(N); e[top] = -(w.U[top] - np.quantile(w.U, 0.95)); e += 0.3 * rng.normal(0, w.U.std(), N)
                e = (e - e.mean()) / e.std() * q * w.U.std()
                w.screen = w.U + e
                for p in pols:
                    fnp, g = X.POLICIES[p]; par = X.parse(tuned.get(p)) if g else None
                    par = tuple(par) if isinstance(par, list) else par
                    nr = 1 if p == "twin_only" else runs
                    res[p].append(float(np.mean([fnp(w, 300, 950000 + s, par)["shipped"] for s in range(nr)])))
            out[kind][q] = {p: pm(v) for p, v in res.items()}
            print(kind, q, {p: round(v[0], 2) for p, v in out[kind][q].items()}, flush=True)
    save("structq", out)


# ------------------------------------------------------------------ pass drift
def sec_drift(runs=200, runs_cv=40):
    out = {}
    for kind, path, V, drop in (("small", "data/bank.jsonl", W.testbed_twin(), (3,)), ("geant", "data/big_bank.jsonl", np.load("data/twin_big.npy"), ())):
        R = records(path); out[kind] = {}
        for lab, kw in (("as measured", {}), ("de-trended passes", {"detrend": True}), ("fourth pass excluded", {"drop": drop})):
            if lab == "fourth pass excluded" and not drop: continue
            P = passes_from(R, (0.55, 0.25, 0.20), **kw)
            # renumber passes 0..k-1
            P = {i: P[q] for i, q in enumerate(sorted(P))}
            plain = {p: pm(v)[0] for p, v in run_pols(full_world(P, V), CORE, 300, runs, 100000).items()}
            per = {}
            for a, b in cv_splits(len(P)) if len(P) != 4 or kind == "geant" else [(list(a), [q for q in range(4) if q not in a]) for a in itertools.combinations(range(4), 2)]:
                for p, v in run_pols(split_world(P, a, b, V), CORE, 300, runs_cv, 200000).items():
                    per.setdefault(p, []).append(100 * float(np.mean(v)))
            out[kind][lab] = {"plain": plain, "cv": {p: float(np.mean(m)) for p, m in per.items()},
                              "cv_diff_loop": {p: float(np.mean(np.array(per[p]) - np.array(per["loop"]))) for p in per}}
            print(kind, lab, {p: (round(plain[p], 1), round(out[kind][lab]["cv"][p], 1)) for p in plain}, flush=True)
    save("drift_passes", out)


# ------------------------------------------------------------------ Holm
def holm(pvals):
    k = sorted(pvals, key=pvals.get); m = len(k); adj = {}; run = 0.0
    for i, key in enumerate(k):
        run = max(run, min(1.0, (m - i) * pvals[key])); adj[key] = run
    return adj


def sec_holm():
    from scipy.stats import ttest_1samp, wilcoxon
    out = {}
    d = json.load(open("results/split_small_all.json"))["draw3_ref2"]
    pv = {}; eff = {}
    for p, r in d.items():
        if p == "loop": continue
        diff = np.array(r["split_means"]) - np.array(d["loop"]["split_means"])
        pv[p] = float(ttest_1samp(diff, 0).pvalue) if diff.std() > 0 else 1.0; eff[p] = float(diff.mean())
    out["small_cv"] = {p: {"diff": eff[p], "p": pv[p], "p_holm": h} for p, h in holm(pv).items()}
    z = json.load(open("results/policies_zoo.json")); out["zoo"] = {}
    for lvl in z:
        worlds = list(z[lvl]); pols = list(z[lvl][worlds[0]])
        m = {p: np.array([np.mean(z[lvl][wn][p]["shipped"]) for wn in worlds]) for p in pols}
        pv = {}; eff = {}
        for p in pols:
            if p == "loop": continue
            diff = m[p] - m["loop"]; eff[p] = 100 * float(diff.mean())
            pv[p] = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        out["zoo"][lvl] = {p: {"diff": eff[p], "p": pv[p], "p_holm": h} for p, h in holm(pv).items()}
    for k, v in [("small_cv", out["small_cv"])] + [(f"zoo {l}", out["zoo"][l]) for l in out["zoo"]]:
        print(k, {p: (round(x["diff"], 2), round(x["p_holm"], 3)) for p, x in v.items()})
    save("holm", out)


# ------------------------------------------------------------------ restart after a regime change
def loop_restart(w1, w2, budget, switch, seed, mode, z=4.0, win=5, blind=False):
    """Loop that meets world w2 from test `switch` on. mode: none | oracle | detect.
    The detector watches the incumbent's re-tests: when the mean of its last `win` re-tests falls
    below its posterior mean by more than z*sigma/sqrt(win), beliefs are discarded (a reframe) and
    the search restarts from the incumbent and its leaders' neighbourhood."""
    state = {"t": 0}
    def draw(c, rng):
        ww = w1 if state["t"] < switch else w2; state["t"] += 1; return ww.draw(c, rng)
    wcomb = S.World(w2.U, draw, w1.sigma, w2.screen, "switch")
    R = S.Run(wcomb, seed); recent = {}
    import collections
    from sdnloop import Belief
    cand = {}
    def add(c):
        if c not in R.b and c not in cand: cand[c] = R.est(c)
    for _ in range(5): add(R.rand())
    restarted = None; trace = []
    def tst(c):
        y = wcomb.draw(c, R.rng)
        if c not in R.b: R.b[c] = Belief(wcomb.sigma)
        mu_before = R.b[c].mu
        R.b[c].update(y); R.tests += 1
        recent.setdefault(c, []).append(y)
    H = (10, 25, 50, 100, 250); cp = {}
    while R.tests < budget:
        for h in H:
            if h not in cp and R.tests >= switch + h and R.b:
                cp[h] = float(w2.U[max(R.b, key=lambda c: R.b[c].mu)] / w2.ustar)
        if mode == "oracle" and restarted is None and R.tests >= switch:
            keep = sorted(R.b, key=lambda c: R.b[c].mu, reverse=True)[:3]; R.b.clear(); recent.clear(); cand.clear()
            for c in keep: add(c)
            restarted = R.tests
        base = sorted(R.b, key=lambda c: R.b[c].mu, reverse=True)[:3] if R.b else [R.rand()]
        b0 = base[R.rng.integers(len(base))]
        for _ in range(5): add(R.mutate(b0))
        if cand:
            ch = max(cand, key=cand.get); del cand[ch]; tst(ch)
        for c in sorted(R.b, key=lambda c: R.b[c].mu, reverse=True)[:3]:
            if R.tests < budget: tst(c)
        if mode == "detect" and restarted is None and R.b:
            L = max(R.b, key=lambda c: R.b[c].mu); h = recent.get(L, [])
            if len(h) >= 2 * win:
                new, old = np.array(h[-win:]), np.array(h[1:-win])   # the first (selection) test is left out
                if new.mean() < old.mean() - z * wcomb.sigma * math.sqrt(1 / win + 1 / len(old)):
                    if blind: wcomb.screen = np.zeros(len(w2.U))
                    keep = sorted(R.b, key=lambda c: R.b[c].mu, reverse=True)[:3]; R.b.clear(); recent.clear(); cand.clear()
                    for c in keep: add(c)
                    restarted = R.tests
    L = max(R.b, key=lambda c: R.b[c].mu)
    return {"shipped": float(w2.U[L] / w2.ustar), "restart_at": restarted, "cp": cp}


def sec_restart(runs=24, stale=False):
    """Regime change: the traffic-matrix landscape of a topology is replaced by another landscape of
    the same topology (a different gravity seed) after 150 of 400 tests; scored against the new one."""
    import glob, os
    tops = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in W.zoo_files()}); out = {}
    for t in tops:
        w1 = W.zoo_world(f"data/zoo/{t}_1.npz", X.NOISE["mid"])
        # the new regime: the landscape with the roles of three knobs exchanged (configuration c now
        # behaves as c XOR mask did), as when a failure makes a backup path the primary one; the
        # mask is chosen so that the old optimum is no longer optimal
        rng = np.random.default_rng(sum(map(ord, t))); best = int(np.argmax(w1.U))
        for _ in range(200):
            mask = int(sum(1 << int(i) for i in rng.choice(w1.n, 3, replace=False)))
            if w1.U[best ^ mask] < 0.97 * w1.ustar: break
        if not stale and os.path.exists("results/restart_stale.json"):   # same changes as in the stale-twin run
            mask = json.load(open("results/restart_stale.json"))[t]["mask"]
        perm = np.arange(w1.U.size) ^ mask
        M1 = np.load(f"data/zoo/{t}_1.npz")["M"]; V1 = np.load(f"data/zoo/{t}_1.npz")["V"]
        w2 = W.zoo_world(f"data/zoo/{t}_1.npz", X.NOISE["mid"]); sm = np.sqrt(max(w2.sigma ** 2 - float(np.mean(M1.var(1, ddof=1))), 0))
        w2 = S.matrix_world(M1[perm], screen=(V1 if stale else V1[perm]), sigma_m=float(sm), name=t + "_shift")
        from scipy.stats import spearmanr
        r = {"mask": mask, "rho_landscapes": float(spearmanr(w1.U, w2.U)[0]),
             "old_opt_in_new": float(w2.U[int(np.argmax(w1.U))] / w2.ustar)}
        for mode in ("none", "detect", "oracle"):
            v = [loop_restart(w1, w2, 400, 150, 31000 + s, mode) for s in range(runs)]
            r[mode] = pm([x["shipped"] for x in v])
            r[mode + "_after"] = {h: pm([x["cp"].get(h, np.nan) for x in v]) for h in (10, 25, 50, 100, 250)}
            if mode == "detect":
                ra = [x["restart_at"] for x in v]; r["detect_rate"] = float(np.mean([a is not None for a in ra]))
                r["detect_delay"] = float(np.mean([a - 150 for a in ra if a is not None and a >= 150])) if any(a is not None and a >= 150 for a in ra) else None
                r["false_alarms"] = float(np.mean([a is not None and a < 150 for a in ra]))
        # no change: does the detector fire falsely?
        v = [loop_restart(w1, w1, 400, 10 ** 9, 31000 + s, "detect") for s in range(runs)]
        r["nochange_detect"] = pm([x["shipped"] for x in v]); r["nochange_false_alarm"] = float(np.mean([x["restart_at"] is not None for x in v]))
        v = [loop_restart(w1, w1, 400, 10 ** 9, 31000 + s, "none") for s in range(runs)]
        r["nochange_none"] = pm([x["shipped"] for x in v])
        out[t] = r; print(t, {k: (round(v[0], 1) if isinstance(v, list) else ({h: round(x[0], 1) for h, x in v.items()} if isinstance(v, dict) else v)) for k, v in r.items()}, flush=True)
    save("restart_stale" if stale else "restart", out)


# ------------------------------------------------------------------ scalability
class FWorld:
    """World with a utility function instead of a table: n knobs, additive effects plus sparse
    pairwise interactions (rugged), Gaussian test noise of sd ratio*sd(U), twin = U + error q*sd(U)."""

    def __init__(self, n, seed, ratio=1.2, q=0.5):
        rng = np.random.default_rng(seed); self.n = n
        self.a = rng.normal(0, 1, n); self.P = rng.normal(0, 1.0, (n, n)) * (rng.random((n, n)) < 3.0 / n)
        self.P = np.triu(self.P, 1); self.tw_a = rng.normal(0, 1, n); self.tw_P = rng.normal(0, 1, (n, n)) * (rng.random((n, n)) < 3.0 / n)
        X0 = (rng.random((20000, n)) < 0.5).astype(float); u = self._raw(X0)
        self.mu0, self.sd0 = float(u.mean()), float(u.std())
        self.cache = {}; self.ustar = self._opt(rng); self.sig = ratio * 0.1; self.q = q
        e = X0 @ self.tw_a + np.einsum("ci,ij,cj->c", X0, self.tw_P, X0); self.e_mu, self.e_sd = float(e.mean()), float(e.std())

    def _raw(self, X):
        return X @ self.a + np.einsum("ci,ij,cj->c", X, self.P, X)

    def bits(self, c):
        return np.array([(c >> i) & 1 for i in range(self.n)], float)

    def U(self, c):
        if c not in self.cache:
            self.cache[c] = 0.5 + 0.1 * (self._raw(self.bits(c)[None])[0] - self.mu0) / self.sd0
        return self.cache[c]

    def twin(self, c):
        x = self.bits(c)[None]; e = (x @ self.tw_a + np.einsum("ci,ij,cj->c", x, self.tw_P, x))[0]
        return self.U(c) + self.q * 0.1 * (e - self.e_mu) / self.e_sd

    def _opt(self, rng):
        best = -1e9
        for s in range(60):   # steepest ascent from random starts on the true utility
            x = (rng.random(self.n) < 0.5).astype(float)
            while True:
                base = self._raw(x[None])[0]; X = np.tile(x, (self.n, 1)); X[np.arange(self.n), np.arange(self.n)] = 1 - x
                g = self._raw(X) - base; i = int(np.argmax(g))
                if g[i] <= 1e-12: break
                x[i] = 1 - x[i]
            best = max(best, base)
        return 0.5 + 0.1 * (best - self.mu0) / self.sd0


class _Lazy:
    def __init__(self, f, size): self.f, self.size = f, size
    def __getitem__(self, c): return self.f(int(c))


def fworld_as_world(F):
    w = S.World.__new__(S.World)
    w.U = _Lazy(F.U, 1 << F.n); w.n = F.n; w.ustar = F.ustar; w.sigma = F.sig
    w.draw = lambda c, rng: F.U(c) + rng.normal(0, F.sig)
    w.screen = _Lazy(F.twin, 1 << F.n); w.name = f"n{F.n}"
    return w


def sec_scale(runs=12):
    out = {}
    for n in (10, 14, 20, 30, 40, 60):
        res = {"cpu_ms_per_test": [], "peak_kib": [], "shipped": [], "tests_to_95": [], "n_proto": []}
        for s in range(runs):
            F = FWorld(n, 500 + s); w = fworld_as_world(F)
            tracemalloc.start(); t0 = time.process_time()
            o = S.loop(w, 1000, 77 + s, trace=True)
            dt = time.process_time() - t0; peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
            # twin evaluations are part of the cost; utility evaluations of the oracle are not: subtract them
            res["cpu_ms_per_test"].append(1000 * dt / o["tests"]); res["peak_kib"].append(peak / 1024)
            res["shipped"].append(o["shipped"]); res["n_proto"].append(o["n_proto"])
            t95 = next((tr["tests"] for tr in o["trace"] if tr["shipped"] >= 0.95), None); res["tests_to_95"].append(t95 if t95 else 1001)
        out[n] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in res.items()}
        out[n]["reached_95"] = float(np.mean([t <= 1000 for t in res["tests_to_95"]]))
        print(n, {k: round(v[0], 3) if isinstance(v, list) else v for k, v in out[n].items()}, flush=True)
    save("scale", out)


def sec_restartstale():
    sec_restart(stale=True)


def sec_restartblind(runs=24):
    """Stale twin after the change; on detection the controller restarts and stops trusting the
    twin (candidates built in the order proposed) until the twin is re-synchronised."""
    import os
    tops = sorted({os.path.basename(f).rsplit("_", 1)[0] for f in W.zoo_files()}); out = {}
    ref = json.load(open("results/restart_stale.json"))
    for t in tops:
        w1 = W.zoo_world(f"data/zoo/{t}_1.npz", X.NOISE["mid"]); mask = ref[t]["mask"]
        perm = np.arange(w1.U.size) ^ mask
        M1 = np.load(f"data/zoo/{t}_1.npz")["M"]; V1 = np.load(f"data/zoo/{t}_1.npz")["V"]
        sm = np.sqrt(max(w1.sigma ** 2 - float(np.mean(M1.var(1, ddof=1))), 0))
        v = []
        for s in range(runs):
            w2 = S.matrix_world(M1[perm], screen=V1.copy(), sigma_m=float(sm), name=t)
            v.append(loop_restart(w1, w2, 400, 150, 31000 + s, "detect", blind=True))
        out[t] = {"detect_blind": pm([x["shipped"] for x in v]), "after": {h: pm([x["cp"].get(h, np.nan) for x in v]) for h in (10, 25, 50, 100, 250)},
                  "rate": float(np.mean([x["restart_at"] is not None for x in v]))}
        print(t, out[t], flush=True)
    save("restart_blind", out)


if __name__ == "__main__":
    globals()["sec_" + sys.argv[1]]()
