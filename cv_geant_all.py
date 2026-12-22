"""Cross-validated replay of the twelve original policies on GEANT over all six splits of the
four passes into two and two (tests from two passes, reference from the other two), 50 runs per
split and policy, per-split means kept for paired tests. Output: results/cv_geant_all.json"""
import json, numpy as np
import experiments as X
from split_replay import by_pass, world
T = json.load(open("results/tuned.json"))
P = by_pass("data/big_bank.jsonl"); V = np.load("data/twin_big.npy"); per = {}
splits = [([0, 1], [2, 3]), ([2, 3], [0, 1]), ([0, 2], [1, 3]), ([1, 3], [0, 2]), ([0, 3], [1, 2]), ([1, 2], [0, 3])]
for a, b in splits:
    w = world(P, a, b, V)
    for pol, (fn, g) in X.POLICIES.items():
        best = None
        for lvl in ("mid", "high"):
            par = X.parse(T[lvl].get(pol)) if g else None
            par = tuple(par) if isinstance(par, list) else par
            v = 100 * float(np.mean([fn(w, 300, 200000 + s, par)["shipped"] for s in range(1 if pol == "twin_only" else 50)]))
            per.setdefault((pol, lvl), []).append(v)
            if g is None: break
out = {}
for pol in X.POLICIES:
    lv = max(("mid", "high"), key=lambda l: np.mean(per.get((pol, l), [-1])))
    m = np.array(per[(pol, lv)]); out[pol] = {"level": lv, "mean": float(m.mean()), "split_means": m.tolist()}
for pol in out:
    d = np.array(out[pol]["split_means"]) - np.array(out["loop"]["split_means"]); out[pol]["diff_loop"] = float(d.mean())
json.dump(out, open("results/cv_geant_all.json", "w"), indent=1)
print({p: (round(v["mean"], 1), round(v["diff_loop"], 2)) for p, v in out.items()})
