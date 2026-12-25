"""map (regime map over lam, s) and local (non-convex local contraction)."""

import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-900:])
    M = [r for r in R if r.get("kind") == "map"]
    g = collections.defaultdict(list)
    for r in M:
        g[(r["ds"], r["lam"])].append(r)
    for key in sorted(g):
        v = g[key]
        ret = [r["retrain_002"] for r in v if r["retrain_002"]]
        ret = m(ret) if ret else float("nan")
        print(
            "\n",
            slug,
            *key,
            "n=%d acc %.3f ‖w‖ %.2f retrain@.002 %.0f @.005 %.0f"
            % (
                len(v),
                m([r["acc_D"] for r in v]),
                m([r["norm"] for r in v]),
                ret,
                m([r["retrain_005"] or float("nan") for r in v]),
            ),
        )
        for i in range(len(v[0]["rows"])):
            x = [r["rows"][i] for r in v]
            line = "  k=%5d" % x[0]["k"]
            for j, cell in enumerate(x[0]["cells"]):
                cs = [y["cells"][j] for y in x]
                au = [c["acc_unl"] for c in cs if "acc_unl" in c]
                line += " | s=%-4g K sc %5.0f (%.2fx) dd %5.0f wc %5.0f acc %s" % (
                    cell["s_rel"],
                    m([c["K_sc"] for c in cs]),
                    (m([c["K_sc"] for c in cs]) + 11) / ret,
                    m([c["K_dd"] for c in cs]),
                    m([c["K_worst"] for c in cs]),
                    ("%.3f" % m(au)) if au else "  -  ",
                )
            print(line)
    Lc = [r for r in R if r.get("kind") == "local"]
    g = collections.defaultdict(list)
    for r in Lc:
        g[(r["ds"], r["k"], r["lam"], r["gam"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            "local",
            *key,
            "n=%d dim %d ‖w‖ %.1f acc %.3f | d0 same-seed %.4g diff-seed %.4g"
            % (
                len(v),
                v[0]["dim"],
                m([r["norm"] for r in v]),
                m([r["accD"] for r in v]),
                m([r["d_same"] for r in v]),
                m([r["d_diff"] for r in v]),
            ),
        )
        for t in sorted(v[0]["same"], key=int):
            print(
                "     t=%5s convex bound %.3f | same seed: ratio %.3f (min %.3f max %.3f) | diff seed: ratio %.3f | retain loss %.4f acc %.3f ‖w‖ %.1f"
                % (
                    t,
                    v[0]["same"][t]["bound"],
                    m([r["same"][t]["ratio"] for r in v]),
                    min(r["same"][t]["ratio"] for r in v),
                    max(r["same"][t]["ratio"] for r in v),
                    m([r["diff"][t]["ratio"] for r in v]),
                    m([r["same"][t]["loss"] for r in v]),
                    m([r["same"][t]["accA"] for r in v]),
                    m([r["same"][t]["normA"] for r in v]),
                )
            )
