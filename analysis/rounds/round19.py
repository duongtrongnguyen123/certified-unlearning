import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-900:])
    R = [r for r in R if r.get("kind") == "op"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["sigma"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            *key,
            "n=%d acc perturbed %.3f clean %.3f | ‖w‖ %.2f dist to clean %.3f"
            % (
                len(v),
                m([r["acc_D"] for r in v]),
                m([r["acc_clean"] for r in v]),
                m([r["norm"] for r in v]),
                m([r["dist_clean"] for r in v]),
            ),
        )
        for i in range(len(v[0]["rows"])):
            x = [r["rows"][i] for r in v]
            line = "  k=%5d eps without removal %.3g |" % (x[0]["k"], m([y["eps_no_removal"] for y in x]))
            for nm in ("gd", "lbfgs", "newton"):
                z = [y[nm] for y in x]
                line += " %s: unlearn %.0f%s retrain %.0f%s (acc %.3f/%.3f) |" % (
                    nm,
                    m([q["unlearn"] for q in z]),
                    "" if all(q["ok_u"] for q in z) else "*",
                    m([q["retrain"] for q in z]),
                    "" if all(q["ok_r"] for q in z) else "*",
                    m([q["acc_u"] for q in z]),
                    m([q["acc_r"] for q in z]),
                )
            print(line)
