import json, glob, collections, statistics as st, sys

m = st.mean


def f(x, n):
    v = [y[n] for y in x if y.get(n) is not None]
    return m(v) if v else float("nan")


for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-400:])
    R = [r for r in R if r.get("kind") == "langevin"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            *key,
            "acc_D %.3f ‖w‖ %.2f n=%d" % (m([r["acc_D"] for r in v]), m([r["norm"] for r in v]), len(v)),
        )
        print(
            "  mode     k | Δtrue   Δdd     Δworst | K_oracle K_dd K_worst | retrain@.005 @.002 | acc_R unl_dd scratchN@Kdd scratchC@Kdd"
        )
        rr = collections.defaultdict(list)
        for r in v:
            for x in r["runs"]:
                rr[(x.get("mode", "rand"), x["k"])].append(x)
        for mk in sorted(rr):
            x = rr[mk]
            print(
                "  %-4s %6d | %-7.3g %-7.3g %-7.3g | %6.0f %6.0f %6.0f | %6.0f %6.0f | %.3f %.3f %.3f %.3f"
                % (
                    mk[0],
                    mk[1],
                    f(x, "delta_true"),
                    f(x, "delta_dd"),
                    f(x, "delta_bound"),
                    f(x, "K_oracle"),
                    f(x, "K_dd"),
                    f(x, "K"),
                    f(x, "retrain_steps_005"),
                    f(x, "retrain_steps_002"),
                    f(x, "acc_R"),
                    f(x, "acc_unlearn_dd"),
                    f(x, "acc_scratch_noisy_Kdd"),
                    f(x, "acc_scratch_clean_Kdd"),
                )
            )
