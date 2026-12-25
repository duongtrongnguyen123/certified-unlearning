import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-600:])
    R = [r for r in R if r.get("kind") == "proof"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            *key,
            "n=%d ‖w‖ %.2f gD %.1e vbar %.1e m2 %.3f (rms %.3f) | cls0: n %d ‖mu‖ %.3f m2 %.3f"
            % (
                len(v),
                m([r["norm"] for r in v]),
                m([r["gD"] for r in v]),
                m([r["vbar"] for r in v]),
                m([r["m2"] for r in v]),
                m([r["m2"] for r in v]) ** 0.5,
                v[0]["n_cls0"],
                m([r["mu_cls0"] for r in v]),
                m([r["m2_cls0"] for r in v]),
            ),
        )
        rows = collections.defaultdict(list)
        for r in v:
            for x in r["rows"]:
                rows[x["k"]].append(x)
        for k in sorted(rows):
            x = rows[k]
            line = "  k=%5d T3 rand: emp %.4g pred %.4g (ratio %.3f)" % (
                k,
                m([y["Ev2_rand"] for y in x]),
                m([y["pred_rand"] for y in x]),
                m([y["Ev2_rand"] / y["pred_rand"] for y in x]),
            )
            if "Ev2_cls" in x[0]:
                line += " | cls: emp %.4g pred %.4g (ratio %.3f)" % (
                    m([y["Ev2_cls"] for y in x]),
                    m([y["pred_cls"] for y in x]),
                    m([y["Ev2_cls"] / y["pred_cls"] for y in x]),
                )
            print(line)
            for mode in ("rand", "cls"):
                z = [y[mode] for y in x if mode in y]
                if not z:
                    continue
                f = lambda n: (
                    m([q[n] for q in z if q.get(n) is not None])
                    if any(q.get(n) is not None for q in z)
                    else float("nan")
                )
                print(
                    "        %-4s ident_err %.1e | sc_ratio max %.3f | contraction max %.4f | K_oracle %.0f K_lo %.0f K_hi %.0f K_dd %.0f | decay u_t/u_0: %s"
                    % (
                        mode,
                        max(q["ident_err"] for q in z),
                        max(q["sc_ratio"] for q in z),
                        max(q["contraction_worst"] for q in z),
                        f("K_oracle"),
                        f("K_lo"),
                        f("K_hi"),
                        f("K_dd"),
                        " ".join(
                            "%s:%.3g" % (t, m([q["curve"][t] for q in z if t in q["curve"]]))
                            for t in sorted(z[0]["curve"], key=int)
                            if all(t in q["curve"] for q in z)
                        ),
                    )
                )
