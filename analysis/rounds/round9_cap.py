import json, glob, collections, statistics as st, sys

m = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-600:])
    R = [r for r in R if r.get("kind") in ("cap", "capvec")]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        ret = m([r["retrain_002"] or float("nan") for r in v])
        qq = [m([r["q_quant"][i] for r in v]) for i in range(5)]
        print(
            "\n",
            slug,
            *key,
            "acc %.3f n=%d retrain@.002 %.0f @.005 %.0f | q quantiles 50/90/99/99.9/max: %s"
            % (
                m([r["acc_D"] for r in v]),
                len(v),
                ret,
                m([r["retrain_005"] or float("nan") for r in v]),
                " ".join("%.3g" % x for x in qq),
            ),
        )
        chk = [x for r in v for x in r["rows"] if x["tau"] == "check"]
        bad = [x for x in chk if x["gradR"] > x["bound"] * (1 + 1e-6)]
        print(
            "  bound check: %d/%d violations, max ratio grad/bound %.3f"
            % (len(bad), len(chk), max(x["gradR"] / x["bound"] for x in chk))
        )
        rows = collections.defaultdict(list)
        for r in v:
            for x in r["rows"]:
                if x["tau"] != "check":
                    rows[(x["k"], str(x["tau"]))].append(x)
        ks = sorted({k for k, _ in rows})
        for k in ks:
            out = []
            best = None
            for (kk, t), x in rows.items():
                if kk != k:
                    continue
                K = m([y["K"] for y in x])
                er = m([y["elig_rand"] for y in x])
                ec = [y["elig_cls"] for y in x if y["elig_cls"] is not None]
                ec = m(ec) if ec else float("nan")
                cost_r = K + (1 - er) * ret
                cost_c = K + (1 - ec) * ret if ec == ec else float("nan")
                out.append((t, K, er, ec, cost_r, cost_c))
            out.sort(key=lambda z: (z[0] == "worst", float(z[0]) if z[0] != "worst" else 0))
            br = min(out, key=lambda z: z[4])
            bc = min([z for z in out if z[5] == z[5]] or out, key=lambda z: z[5])
            print(
                "  k=%5d best rand: tau %-6s K %5.0f elig %.2f E[cost] %6.0f (%.2fx retrain) | best cls: tau %-6s K %5.0f elig %.2f E %6.0f (%.2fx)"
                % (
                    k,
                    br[0][:6],
                    br[1],
                    br[2],
                    br[4],
                    br[4] / ret,
                    bc[0][:6],
                    bc[1],
                    bc[3],
                    bc[5],
                    bc[5] / ret,
                )
            )
            print(
                "        "
                + "  ".join("τ%s:K%.0f/r%.2f/c%.2f" % (t[:5], K, er, ec) for t, K, er, ec, _, _ in out)
            )
