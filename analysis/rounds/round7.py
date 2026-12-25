import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for f in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(f)]
    err = [r for r in R if "error" in r]
    if err:
        print("ERRORS", len(err), err[0]["error"][-400:])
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
            "acc_D %.3f norm %.2f c %.5f n=%d"
            % (m([r["acc_D"] for r in v]), m([r["norm"] for r in v]), v[0]["c"], len(v)),
        )
        rr = collections.defaultdict(list)
        for r in v:
            for x in r["runs"]:
                rr[x["k"]].append(x)
        for k in sorted(rr):
            x = rr[k]
            f = lambda n: m([y[n] for y in x]) if n in x[0] else float("nan")
            line = "  k=%5d Δtrue %.3g Δbound %.3g (‖w‖ %.2f) K %d K_oracle %d | acc_R %.3f" % (
                k,
                f("delta_true"),
                f("delta_bound"),
                m([r["norm"] for r in v]),
                f("K"),
                f("K_oracle"),
                f("acc_R"),
            )
            if "acc_unlearn" in x[0]:
                line += (
                    " | after K: unlearn %.3f scratch-noisy %.3f scratch-clean %.3f | dist→R unlearn %.3g scratch %.3g"
                    % (
                        f("acc_unlearn"),
                        f("acc_scratch_noisy"),
                        f("acc_scratch_clean"),
                        f("dist_unlearn_R"),
                        f("dist_scratch_R"),
                    )
                )
                P = lambda y, c: [y[c][t] for t in sorted(y[c], key=int)]
                nn_ = min(len(y["curve_unlearn"]) for y in x)
                line += (
                    "\n        curve @K/8,K/4,K/2,K: unl "
                    + " ".join("%.3f" % m([P(y, "curve_unlearn")[i] for y in x]) for i in range(nn_))
                    + " | scratch-noisy "
                    + " ".join("%.3f" % m([P(y, "curve_scratch_noisy")[i] for y in x]) for i in range(nn_))
                    + " | scratch-clean "
                    + " ".join("%.3f" % m([P(y, "curve_scratch_clean")[i] for y in x]) for i in range(nn_))
                )
            print(line)
