"""Headroom of the emulation: (1) throughput of the userspace OVS datapath on the path
s1-s2-s5 with the TBF shapers removed; (2) CPU share of ovs-vswitchd and of the iperf3
processes during ordinary tests with the shapers in place. Output: results/datapath_capacity.json."""
import json, os, shlex, subprocess, time, random
import testbed as tb

def proc_cpu(names):
    tot = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try:
            comm = open(f"/proc/{pid}/comm").read().strip()
            if comm in names:
                f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
                tot[comm] = tot.get(comm, 0) + int(f[11]) + int(f[12])
        except Exception: pass
    return tot

def sysjiffies():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return sum(v)

res = {}
# (2) CPU shares during ordinary 5 s tests of random configurations
rng = random.Random(3); shares = []
for k in range(12):
    x = [rng.random() < 0.5 for _ in range(tb.NF)]; x = [int(v) for v in x]
    tb.install(x); time.sleep(0.3)
    names = {"ovs-vswitchd", "iperf3", "ping"}
    a, j0 = proc_cpu(names), sysjiffies()
    tb.measure(5, {b: rng.choice(tb.BG_RATES) for b in tb.BG})
    b, j1 = proc_cpu(names), sysjiffies()
    # /proc/stat counts all CPUs; process jiffies are per CPU-time -> share of total capacity
    shares.append({n: (b.get(n, 0) - a.get(n, 0)) / max(1, j1 - j0) for n in names})
res["cpu_share_during_tests"] = {n: sum(s[n] for s in shares) / len(shares) for n in shares[0]}
res["n_cpus"] = os.cpu_count()
# (1) unshaped capacity on s1-s2-s5 (F1's default path), single and five parallel TCP streams
for dev in ["s1s2", "s2s1", "s2s5", "s5s2"]:
    tb.sh(f"tc qdisc del dev {dev} root", check=False)
tb.sh("ip netns exec h1 tc qdisc del dev h1-eth0 root", check=False)
tb.install([0] * tb.NF); time.sleep(0.5)
for P in (1, 5):
    out = tb.sh(f"ip netns exec h1 iperf3 -c {tb.ip_of('h5')} -p 5201 -t 5 -P {P} -J", check=False)
    try: res[f"unshaped_mbps_P{P}"] = json.loads(out)["end"]["sum_received"]["bits_per_second"] / 1e6
    except Exception as e: res[f"unshaped_mbps_P{P}"] = None
json.dump(res, open("results/datapath_capacity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
