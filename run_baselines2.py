"""Review round 1: the added baselines (successive halving, racing, noisy GP-BO with and without
the twin as prior mean, tabular Q-learning, REINFORCE) against the loop, pre-screened UCB and
measure-once, in plain replay, cross-validated replay (small testbed and GEANT) and on the Zoo
evaluation worlds. Parameters tuned on the Zoo training worlds at the high noise level, as for
the original policies. Usage: python3 run_baselines2.py [tune|small|geant|zoo]"""
import json, sys, math, itertools, numpy as np
import worlds as W, sdnloop as S, experiments as X, baselines2 as B
from split_replay import by_pass, world

REF = {k: X.POLICIES[k] for k in ("loop", "ucb_screen", "measure_once", "twin_only")}


def runs_for(pol, base):
    return max(6, base // 5) if pol.startswith("gpbo") else base


def ci(v):
    v = np.asarray(v, float); return [100 * float(v.mean()), 100 * 1.96 * float(v.std(ddof=1)) / math.sqrt(len(v)) if len(v) > 1 else 0.0]


def evaluate(w, tuned, budget, runs, seed0):
    out = {}
    for pol, (fn, g) in {**REF, **B.NEW}.items():
        if pol in B.NEW:
            par = tuned[pol]; par = tuple(par) if isinstance(par, list) else par
        else:
            par = X.parse(json.load(open("results/tuned.json"))["high"].get(pol)) if g else None
            par = tuple(par) if isinstance(par, list) else par
        n = 1 if pol == "twin_only" else runs_for(pol, runs)
        out[pol] = [fn(w, budget, seed0 + s, par)["shipped"] for s in range(n)]
    return out


def tune():
    tr, _ = X.zoo_split(); ws = [W.zoo_world(f, X.NOISE["high"]) for f in tr]; best = {}
    for pol, (fn, g) in B.NEW.items():
        sc = {}
        for par in B.GRID[g]:
            p = (par[0], True) if pol == "sh_twin" else par
            r = 2 if pol.startswith("gpbo") else 8
            sc[json.dumps(par)] = float(np.mean([fn(w, 300, 7000 + s, par)["shipped"] for w in ws for s in range(r)]))
        best[pol] = json.loads(max(sc, key=sc.get)); print("tuned", pol, best[pol], sc, flush=True)
    json.dump(best, open("results/tuned_baselines2.json", "w"), indent=1)


def small():
    T = json.load(open("results/tuned_baselines2.json")); res = {}
    w = W.testbed_world()
    for budget in (100, 300):
        r = evaluate(w, T, budget, 200, 100000); res[f"plain_{budget}"] = {p: ci(v) for p, v in r.items()}
        print("small plain", budget, {p: round(v[0], 1) for p, v in res[f"plain_{budget}"].items()}, flush=True)
    P = by_pass("data/bank.jsonl"); V = W.testbed_twin(); per = {}
    for a in itertools.combinations(range(5), 3):
        b = [q for q in range(5) if q not in a]
        r = evaluate(world(P, list(a), b, V), T, 300, 50, 200000)
        for p, v in r.items(): per.setdefault(p, []).append(float(np.mean(v)))
    res["cv_draw3"] = {p: {"mean": 100 * float(np.mean(m)), "diff_loop": 100 * float(np.mean(np.array(m) - np.array(per["loop"]))),
                           "diff_sd": 100 * float(np.std(np.array(m) - np.array(per["loop"]), ddof=1)), "split_means": m} for p, m in per.items()}
    print("small cv", {p: round(v["mean"], 1) for p, v in res["cv_draw3"].items()}, flush=True)
    json.dump(res, open("results/baselines2_small.json", "w"), indent=1)


def geant():
    T = json.load(open("results/tuned_baselines2.json")); res = {}
    w = W.big_world()
    r = evaluate(w, T, 300, 200, 100000); res["plain_300"] = {p: ci(v) for p, v in r.items()}
    print("geant plain", {p: round(v[0], 1) for p, v in res["plain_300"].items()}, flush=True)
    P = by_pass("data/big_bank.jsonl"); V = np.load("data/twin_big.npy"); per = {}
    for a, b in [([0, 1], [2, 3]), ([2, 3], [0, 1]), ([0, 2], [1, 3]), ([1, 3], [0, 2]), ([0, 3], [1, 2]), ([1, 2], [0, 3])]:
        r = evaluate(world(P, a, b, V), T, 300, 50, 200000)
        for p, v in r.items(): per.setdefault(p, []).append(float(np.mean(v)))
    res["cv"] = {p: {"mean": 100 * float(np.mean(m)), "diff_loop": 100 * float(np.mean(np.array(m) - np.array(per["loop"]))),
                     "diff_sd": 100 * float(np.std(np.array(m) - np.array(per["loop"]), ddof=1)), "split_means": m} for p, m in per.items()}
    print("geant cv", {p: round(v["mean"], 1) for p, v in res["cv"].items()}, flush=True)
    json.dump(res, open("results/baselines2_geant.json", "w"), indent=1)


def zoo():
    T = json.load(open("results/tuned_baselines2.json")); _, ev = X.zoo_split(); per = {}
    ev = [f for f in ev if f.endswith("_1.npz")]   # one evaluation landscape per topology (8)
    for f in ev:
        w = W.zoo_world(f, X.NOISE["high"]); r = evaluate(w, T, 300, 20, 0)
        for p, v in r.items(): per.setdefault(p, []).append(float(np.mean(v)))
        print("zoo", w.name, {p: round(100 * np.mean(v), 1) for p, v in r.items()}, flush=True)
    res = {p: {"mean": 100 * float(np.mean(m)), "diff_loop": 100 * float(np.mean(np.array(m) - np.array(per["loop"]))),
               "hw": 100 * 1.96 * float(np.std(np.array(m) - np.array(per["loop"]), ddof=1)) / math.sqrt(len(m)), "world_means": m} for p, m in per.items()}
    json.dump(res, open("results/baselines2_zoo.json", "w"), indent=1)


if __name__ == "__main__":
    {"tune": tune, "small": small, "geant": geant, "zoo": zoo}[sys.argv[1]]()
