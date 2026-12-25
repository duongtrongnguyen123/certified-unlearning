import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-800:])
    R = [r for r in R if r.get("kind") == "adv"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            *key,
            "n=%d rms|v| %.3f max|v| %.3f worst const %.3f (2√2=2.83)"
            % (
                len(v),
                m([r["m2"] for r in v]) ** 0.5,
                m([r["qmax"] for r in v]),
                m([r["worst_const"] for r in v]),
            ),
        )
        print(
            "      k | |mean v|: adversarial  top-norm  class0  random(rms) | adv/worst-const | Δ true / dd / worst | sc ratio | K oracle / dd / worst | classes in adv set"
        )
        for i in range(len(v[0]["rows"])):
            x = [r["rows"][i] for r in v]
            f = lambda n: (
                m([y[n] for y in x if y.get(n) is not None])
                if any(y.get(n) is not None for y in x)
                else float("nan")
            )
            print(
                "  %5d | %.3f  %.3f  %.3f  %.4f | %.3f | %.3g / %.3g / %.3g | %.2f | %.0f / %.0f / %.0f | %.1f"
                % (
                    x[0]["k"],
                    f("adv"),
                    f("topq"),
                    f("cls0"),
                    f("rand_rms"),
                    m([y["adv"] / r["worst_const"] for y, r in zip(x, v)]),
                    f("delta_true"),
                    f("delta_dd"),
                    f("delta_worst"),
                    m([y["delta_true"] / y["delta_dd"] for y in x]),
                    f("K_oracle"),
                    f("K_dd"),
                    f("K_worst"),
                    f("n_classes_in_adv"),
                )
            )
