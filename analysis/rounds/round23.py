import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-900:])
    R = [r for r in R if r.get("kind") == "nscale"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"])].append(r)
    for key in sorted(g):
        v = g[key]
        print("\n", slug, *key, "n=%d p=%d" % (len(v), v[0]["p"]))
        for i in range(len(v[0]["rows"])):
            x = [r["rows"][i] for r in v]
            f = lambda n: (
                m([y[n] for y in x if y.get(n) is not None])
                if any(y.get(n) is not None for y in x)
                else float("nan")
            )
            line = "  n=%6d acc %.3f (OP %.3f) ‖w‖ %.1f GD-retrain %5.0f sigma %.2f |" % (
                x[0]["n"],
                f("acc"),
                f("acc_op"),
                f("norm"),
                f("retrain_gd"),
                f("sigma"),
            )
            for j, c in enumerate(x[0]["cells"]):
                cs = [y["cells"][j] for y in x]
                line += " %s(k=%d): Δ %.3g K %.0f | eps0 %.2f newton %.0f/%.0f |" % (
                    c["name"],
                    c["k"],
                    m([q["delta_dd"] for q in cs]),
                    m([q["K_dd"] for q in cs]),
                    m([q["eps0"] for q in cs]),
                    m([q["newton_unlearn"] for q in cs]),
                    m([q["newton_retrain"] for q in cs]),
                )
            print(line)
