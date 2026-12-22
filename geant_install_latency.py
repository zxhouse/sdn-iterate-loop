"""Deployment latency on the 40-switch GEANT testbed: time to compile and push a configuration
(diff-based: only switches whose tables change are written) for local transitions (one or two
knobs, as the loop's variants) and random transitions; no traffic. Output: data/geant_install.jsonl"""
import json, random, time
import bigbed as B
rng = random.Random(5); out = open("data/geant_install.jsonl", "w")
x = [0] * B.NF; B.install(x)
for k in range(240):
    kind = "local" if k % 2 == 0 else "random"
    if kind == "local":
        y = list(x)
        for i in rng.sample(range(B.NF), rng.choice([1, 2])): y[i] ^= 1
    else:
        y = [int(rng.random() < 0.5) for _ in range(B.NF)]
    st = json.load(open(B.STATE)); before = dict(st.get("tables", {}))
    t0 = time.perf_counter(); B.install(y); dt = time.perf_counter() - t0
    after = json.load(open(B.STATE))["tables"]
    nsw = sum(1 for kk in after if not kk.startswith("L") and before.get(kk) != after[kk])
    nl = sum(1 for kk in after if kk.startswith("L") and before.get(kk) != after[kk])
    out.write(json.dumps({"kind": kind, "sec": dt, "switches": nsw, "links": nl}) + "\n"); x = y
print("done")
