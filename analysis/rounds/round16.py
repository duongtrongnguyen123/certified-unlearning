import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-800:])
    R = [r for r in R if r.get("kind") == "sc2"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print("\n", slug, *key, "n=%d" % len(v))
        for i in range(len(v[0]["rows"])):
            x = [r["rows"][i] for r in v]
            f = lambda n: m([y[n] for y in x])
            print(
                "  k=%5d Δtrue %.4g Δdd %.4g | K_oracle %.0f K_dd %.0f"
                % (x[0]["k"], f("delta_true"), f("delta_dd"), f("K_oracle"), f("K_dd"))
            )
            for j, var in enumerate(x[0]["variants"]):
                ts = [t for t in var["marks"] if all(t in y["variants"][j]["marks"] for y in x)]
                viol = sum(
                    y["variants"][j]["marks"][t] < y["delta_true"] * (1 - 1e-9)
                    for y in x
                    for t in y["variants"][j]["marks"]
                )
                print(
                    "     frac %-6g viol %d | " % (var["frac"], viol)
                    + "  ".join(
                        "it%s: Δ/true %.2f K %.0f (+%.1f passes = %.0f)"
                        % (
                            t,
                            m([y["variants"][j]["marks"][t] / y["delta_true"] for y in x]),
                            m([y["variants"][j]["K"][t] for y in x]),
                            int(t) * var["frac"] + 1,
                            m([y["variants"][j]["K"][t] for y in x]) + int(t) * var["frac"] + 1,
                        )
                        for t in sorted(ts, key=int)
                    )
                )
