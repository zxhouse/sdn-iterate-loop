"""Combined comparison of all 18 policies (review round 1): plain replay after 300 tests and
cross-validated differences to the loop on both testbeds, and differences on the Zoo landscapes
at high noise, with Holm-adjusted p-values. Output: results/combined.json and LaTeX rows."""
import json, numpy as np
from scipy.stats import ttest_1samp, wilcoxon
R = lambda n: json.load(open(f"results/{n}.json"))
def holm(p):
    k = sorted(p, key=p.get); m = len(k); out = {}; run = 0
    for i, x in enumerate(k):
        run = max(run, min(1, (m - i) * p[x])); out[x] = run
    return out
NAMES = [("random", "Random search"), ("hill", "Hill-climbing"), ("eps", "$\\varepsilon$-greedy"), ("thompson", "Thompson"),
         ("ucb", "UCB"), ("ucb_screen", "UCB, pre-screened"), ("measure_once", "Measure-once"), ("twin_only", "Twin only"),
         ("twin_validate", "Sim.-then-validate"), ("loop_blind", "Loop, no pre-screen"), ("loop_twinstart", "Twin-seeded loop"),
         ("sh", "Successive halving"), ("sh_twin", "Succ. halving, twin"), ("racing", "Racing"), ("gpbo", "GP-BO"),
         ("gpbo_twin", "GP-BO, twin prior"), ("qlearn", "Q-learning"), ("reinforce", "REINFORCE"), ("loop", "Loop")]
NEW = {"sh", "sh_twin", "racing", "gpbo", "gpbo_twin", "qlearn", "reinforce"}
pt = R("policies_testbed"); ptm = R("policies_testbed_mid"); bp = R("big_policies")
b2s, b2g, b2z = R("baselines2_small"), R("baselines2_geant"), R("baselines2_zoo")
ssa = R("split_small_all")["draw3_ref2"]; cvg = R("cv_geant_all"); pz = R("policies_zoo")["high"]
row = {}
for k, _ in NAMES:
    r = {}
    if k in NEW:
        r["s300"] = b2s["plain_300"][k][0]; r["g300"] = b2g["plain_300"][k][0]
        r["scv"] = b2s["cv_draw3"][k]["diff_loop"]; r["scv_d"] = np.array(b2s["cv_draw3"][k]["split_means"]) - np.array(b2s["cv_draw3"]["loop"]["split_means"])
        r["gcv"] = b2g["cv"][k]["diff_loop"]; r["gcv_d"] = np.array(b2g["cv"][k]["split_means"]) - np.array(b2g["cv"]["loop"]["split_means"])
        r["z"] = b2z[k]["diff_loop"]; r["z_d"] = np.array(b2z[k]["world_means"]) - np.array(b2z["loop"]["world_means"])
    else:
        r["s300"] = 100 * max(np.mean(pt["300"][k]["shipped"]), np.mean(ptm["300"][k]["shipped"]))
        r["g300"] = 100 * max(np.mean(bp[l]["300"][k]["shipped"]) for l in ("mid", "high"))
        r["scv_d"] = np.array(ssa[k]["split_means"]) - np.array(ssa["loop"]["split_means"]); r["scv"] = float(r["scv_d"].mean())
        r["gcv_d"] = np.array(cvg[k]["split_means"]) - np.array(cvg["loop"]["split_means"]); r["gcv"] = float(r["gcv_d"].mean())
        worlds = list(pz); r["z_d"] = 100 * (np.array([np.mean(pz[w][k]["shipped"]) for w in worlds]) - np.array([np.mean(pz[w]["loop"]["shipped"]) for w in worlds])); r["z"] = float(r["z_d"].mean())
    row[k] = r
pv = {c: {} for c in ("scv", "gcv", "z")}
for k, _ in NAMES:
    if k == "loop": continue
    for c in pv:
        d = row[k][c + "_d"]
        pv[c][k] = float(ttest_1samp(d, 0).pvalue) if d.std() > 0 else 1.0
adj = {c: holm(pv[c]) for c in pv}
lines = []
def f(x, c, k):
    if k == "loop": return "--"
    star = "$^{*}$" if adj[c][k] < 0.05 else ""
    return f"${x:+.1f}${star}"
for k, n in NAMES:
    r = row[k]
    lines.append(f"{n} & ${r['s300']:.1f}$ & {f(r['scv'],'scv',k)} & ${r['g300']:.1f}$ & {f(r['gcv'],'gcv',k)} & {f(r['z'],'z',k)}\\\\")
print("\n".join(lines))
json.dump({k: {c: (v if not isinstance(v, np.ndarray) else v.tolist()) for c, v in r.items()} for k, r in row.items()} | {"holm": adj, "p": pv}, open("results/combined.json", "w"), indent=1)
