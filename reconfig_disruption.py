"""Service disruption and deployment latency of a reconfiguration on the live small testbed.
For each transition a -> b the network runs configuration a; six ICMP streams (the five demand
pairs and the probe pair) send one echo request every 5 ms for 2 s; after 1 s the controller
installs b exactly as in a test (meters, flow tables with OpenFlow bundles, link power state).
Recorded per transition: install time (and its parts), echo requests lost per stream and the
longest gap between consecutive replies. Transition kinds: none (b = a, control), local (b
differs from a in one or two knobs, as the loop's variants) and random (independent b).
Output: data/reconfig_disruption.jsonl"""
import json, random, re, shlex, subprocess, time, sys
import testbed as tb

INT, DUR = 0.005, 3.0
N = int(DUR / INT)
PAIRS = {f: (v[0], v[1]) for f, v in tb.FLOWS.items()}; PAIRS["PR"] = (tb.PROBE[0], tb.PROBE[1])


def timed_install(x):
    t0 = time.perf_counter()
    flows, meters, paths, asleep = tb.compile_config(x); t1 = time.perf_counter()
    for s in tb.SW:
        tb.sh(f"ovs-ofctl -O OpenFlow13 del-meters {s}", check=False)
        for m in meters[s]:
            tb.sh(f"ovs-ofctl -O OpenFlow13 add-meter {s} {m}")
        fn = f"/tmp/flows_{s}.txt"; open(fn, "w").write("\n".join(flows[s]) + "\n")
        tb.sh(f"ovs-ofctl -O OpenFlow13 --bundle replace-flows {s} {fn}")
    t2 = time.perf_counter()
    for (a, b) in tb.LINKS:
        st = "down" if (a, b) in asleep else "up"
        tb.sh(f"ip link set {tb.lname(a, b)} {st}; ip link set {tb.lname(b, a)} {st}")
    t3 = time.perf_counter()
    return {"compile": t1 - t0, "tables": t2 - t1, "links": t3 - t2, "total": t3 - t0}


def transition(a, b):
    tb.install(a); time.sleep(0.5)
    ps = {}
    for f, (s, d) in PAIRS.items():
        cmd = f"ip netns exec {s} ping -n -D -i {INT} -W 1 -c {N} {tb.ip_of(d)}"
        ps[f] = subprocess.Popen(shlex.split(cmd), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    time.sleep(1.0)
    tin = time.time(); it = timed_install(b)
    res = {"a": "".join(map(str, a)), "b": "".join(map(str, b)), "install": it, "t_install": tin, "streams": {}}
    for f, p in ps.items():
        out, _ = p.communicate(timeout=DUR + 10)
        seqs = sorted(int(m.group(1)) for m in re.finditer(r"icmp_seq=(\d+)", out))
        gaps = [s2 - s1 for s1, s2 in zip([0] + seqs, seqs + [N + 1])]
        res["streams"][f] = {"recv": len(seqs), "lost": N - len(seqs), "max_gap_ms": 1000 * INT * max(gaps)}
    return res


def neighbour(a, rng):
    b = list(a)
    for i in rng.sample(range(tb.NF), rng.choice([1, 2])): b[i] ^= 1
    return b


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = random.Random(11); out = open("data/reconfig_disruption.jsonl", "a")
    order = ["none", "local", "random"] * reps; rng.shuffle(order)
    for k, kind in enumerate(order):
        a = [int(rng.random() < 0.5) for _ in range(tb.NF)]
        b = list(a) if kind == "none" else (neighbour(a, rng) if kind == "local" else [int(rng.random() < 0.5) for _ in range(tb.NF)])
        r = transition(a, b); r["kind"] = kind
        out.write(json.dumps(r) + "\n"); out.flush()
        if k % 20 == 0: print(k, kind, round(r["install"]["total"], 3), {f: s["lost"] for f, s in r["streams"].items()}, flush=True)
    print("done")
