import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-800:])
    R = [r for r in R if r.get("kind") == "sc"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print("\n", slug, *key, "n=%d" % len(v))
        print(
            "  mode     k | Δ true    sc      quad    dd      worst | true/sc true/dd | phi0 phi_fin iters | K oracle / sc / dd / worst | violations"
        )
        rows = collections.defaultdict(list)
        for r in v:
            for x in r["rows"]:
                rows[(x["mode"], x["k"])].append(x)
        for mk in sorted(rows):
            x = rows[mk]
            f = lambda n: m([y[n] for y in x])
            print(
                "  %-4s %5d | %-8.3g %-7.3g %-7.3g %-7.3g %-7.3g | %.2f %.2f | %.2f %.2f %.0f | %.0f / %.0f / %.0f / %.0f | %d"
                % (
                    mk[0],
                    mk[1],
                    f("delta_true"),
                    f("delta_sc"),
                    f("delta_quad"),
                    f("delta_dd"),
                    f("delta_worst"),
                    m([y["delta_true"] / y["delta_sc"] for y in x]),
                    m([y["delta_true"] / y["delta_dd"] for y in x]),
                    f("phi0"),
                    f("phi_final"),
                    m([len(y["hist"]) - 1 for y in x]),
                    f("K_oracle"),
                    f("K_sc"),
                    f("K_dd"),
                    f("K_worst"),
                    sum(y["delta_true"] > y["delta_sc"] * (1 + 1e-6) for y in x),
                )
            )
