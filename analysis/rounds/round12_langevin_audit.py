import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-800:])
    R = [r for r in R if r.get("kind") == "lvaudit"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"], r["k"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            *key,
            "n=%d n0=%d Δtrue %.4g K_oracle %.0f R=%d"
            % (len(v), v[0]["n0"], m([r["delta_true"] for r in v]), m([r["K_oracle"] for r in v]), v[0]["R"]),
        )
        for i in range(max(len(r["rows"]) for r in v)):
            x = [r["rows"][i] for r in v if len(r["rows"]) > i]
            f = lambda n: m([y[n] for y in x])
            print(
                "   K≈%4.0f |u|/c^KΔ %.3f sd/sd_max %.3f | mu_hat %.3f ±%.3f  rho_hat %.4f  bound %.4f  ratio %.2f | skew %+.2f kurt %.2f"
                % (
                    f("K"),
                    m([y["u_norm"] / y["u_pred_c"] for y in x]),
                    m([y["sd"] / y["sd_max"] for y in x]),
                    f("mu_hat"),
                    x[0]["mu_se"],
                    f("rho_hat"),
                    f("rho_bound"),
                    m([y["rho_hat"] / y["rho_bound"] for y in x]),
                    f("skew"),
                    f("kurt"),
                )
            )
