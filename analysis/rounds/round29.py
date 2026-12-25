"""fresh-noise certificate (Theorem 10) and the authors'-protocol trajectories."""

import json, glob, collections, statistics as st

m = st.mean
for sl in ("cu-fresh-mnist", "cu-fresh-c10", "cu-fresh-c100"):
    g = collections.defaultdict(list)
    for f in glob.glob(f"results/*/*/{sl}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "error":
                print("ERR", r["err"][-300:])
            if r.get("kind") == "op":
                for x in r["rows"]:
                    g[(r["lam"], r["sigma"], x["k"])].append(x)
    for k in sorted(g):
        x = g[k]
        print(
            sl,
            k,
            "n=%d" % len(x),
            " ".join(
                "%s %.1f/%.1f%s"
                % (
                    n,
                    m(y[n]["unlearn"] for y in x),
                    m(y[n]["retrain"] for y in x),
                    "" if all(y[n]["ok_u"] and y[n]["ok_r"] for y in x) else "*",
                )
                for n in ("newton", "lbfgs", "gd")
            ),
            "acc noisy %.4f exact %.4f" % (m(y["acc_noisy"] for y in x), m(y["acc_exact"] for y in x)),
        )
C = collections.defaultdict(dict)
for sl in ("cu-traj-a", "cu-traj-b"):
    for f in glob.glob(f"results/*/*/{sl}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "budget":
                C[r["method"]].setdefault(r["B"], {})[r["seed"]] = dict(map(tuple, r["curve"]))
if C:
    E = (1, 4, 7, 10, 16, 25, 34, 50)
    print("val acc along one 50-epoch run; best config per epoch (chosen on the 3-seed mean)")
    print("%-14s" % "", "".join("%7d" % e for e in E), "| first epoch reaching .40 .45 .50 .55")
    for me, bs in sorted(C.items()):
        avg = {B: {e: m(c[e] for c in v.values()) for e in range(1, 51)} for B, v in bs.items()}
        best = {e: max(a[e] for a in avg.values()) for e in range(1, 51)}
        print(
            "%-14s" % me,
            "".join("%7.3f" % best[e] for e in E),
            "|",
            [next((e for e in range(1, 51) if best[e] >= t), None) for t in (0.4, 0.45, 0.5, 0.55)],
            "seeds",
            {B: len(v) for B, v in bs.items()},
        )
