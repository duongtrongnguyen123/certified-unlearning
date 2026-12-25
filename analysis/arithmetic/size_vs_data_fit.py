"""Pre-specified analysis of design/size_vs_data.md"""

import sys, json, glob, collections, numpy as np

PAT = sys.argv[1] if len(sys.argv) > 1 else "cu-size-data-*"
R = collections.defaultdict(dict)
for f in glob.glob(f"results/*/*/{PAT}/*.jsonl"):
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            R[(r["Wt"], r["N"], r["seed"])][r["m"]] = r
ok = {k: v for k, v in R.items() if v["before"]["learned"] and v["retrained"]["learned"]}
print("runs", len(R), "valid", len(ok), "never learned:", sorted(set(R) - set(ok)))
cells = collections.defaultdict(list)
[cells[k[:2]].append(k[2]) for k in ok]
use = {k: v for k, v in ok.items() if len(cells[k[:2]]) >= 3}
print("cells", len(cells), "left out (<3 seeds):", [c for c in cells if len(cells[c]) < 3])
Ws, Ns = sorted({k[0] for k in use}), sorted({k[1] for k in use})
OUT = {"G before (primary)": lambda v: v["before"]["G"] - v["retrained"]["G"]}
for m in ("before", "s200", "r10", "r25", "s1000"):
    OUT["AUC " + m] = lambda v, m=m: v[m]["auc"] - v["retrained"]["auc"]
OUT["steps to learn"] = lambda v: v["before"]["learned"]
rng = np.random.default_rng(0)


def fit(keys, y, extra=None):
    S = sorted({k[2] for k in keys})
    X = [
        [np.log2(k[0]), np.log2(k[1])] + [float(k[2] == s) for s in S] + ([extra(use[k])] if extra else [])
        for k in keys
    ]
    return np.linalg.lstsq(np.array(X), np.array([y(use[k]) for k in keys]), rcond=None)[0]


for nm, g in OUT.items():
    print("\n" + nm + "\n        N=" + "".join("%9d" % n for n in Ns))
    [
        print(
            "W=%7d" % w
            + "".join(
                (
                    "%9.3f" % np.mean([g(use[(w, n, s)]) for s in cells[(w, n)]])
                    if (w, n) in cells and len(cells[(w, n)]) > 2
                    else "        -"
                )
                for n in Ns
            )
        )
        for w in Ws
    ]
    if nm.startswith("steps"):
        continue
    K = list(use)
    S = sorted({k[2] for k in K})
    B = []
    for _ in range(2000):
        pick = rng.choice(S, len(S))
        X, Y = [], []
        for i, s in enumerate(pick):
            for k in K:
                if k[2] == s:
                    X.append([np.log2(k[0]), np.log2(k[1])] + [float(i == j) for j in range(len(pick))])
                    Y.append(g(use[k]))
        c = np.linalg.lstsq(np.array(X), np.array(Y), rcond=None)[0]
        B.append((c[0], c[1], c[0] + c[1]))
    c = fit(K, g)
    q = np.percentile(B, [2.5, 97.5], axis=0)
    print(
        "  per doubling: size %+.3f [%.3f, %.3f]  data %+.3f [%.3f, %.3f]  sum %+.3f [%.3f, %.3f]"
        % (c[0], *q[:, 0], c[1], *q[:, 1], c[0] + c[1], *q[:, 2])
    )
    if nm.startswith("G"):
        e = fit(K, g, lambda v: np.log2(v["before"]["learned"]))
        print("  exploratory, with log steps added: size %+.3f data %+.3f steps %+.3f" % (e[0], e[1], e[-1]))
