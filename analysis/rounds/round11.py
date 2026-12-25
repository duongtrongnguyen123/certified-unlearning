import json, glob, collections, statistics as st, sys

m = st.mean


def f(x, n):
    v = [y[n] for y in x if y.get(n) is not None]
    return (m(v), len(v)) if v else (float("nan"), 0)


for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-600:])
    R = [r for r in R if r.get("kind") == "sgd"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print("\n", slug, *key, "acc_D %.3f n=%d" % (m([r["acc_D"] for r in v]), len(v)))
        print(
            "      k      b | K_dd K_worst | acc_unl dd/worst | retrain steps to: unl-.002 (hit n)  D-.005   D-.002 | best retrain acc | K_dd/retrain_to_unl"
        )
        rows = collections.defaultdict(list)
        for r in v:
            for x in r["rows"]:
                rows[(x["k"], -x["b"])].append(x)
        for k, nb in sorted(rows):
            x = rows[(k, nb)]
            ru, nu = f(x, "retrain_to_unl")
            r5, n5 = f(x, "retrain_005")
            r2, n2 = f(x, "retrain_002")
            kd = f(x, "K_dd")[0]
            print(
                "  %5d %6d | %5.0f %5.0f | %.3f %.3f | %7.0f (%d/%d) %7.0f (%d) %7.0f (%d) | %.3f | %s"
                % (
                    k,
                    -nb,
                    kd,
                    f(x, "K_worst")[0],
                    f(x, "acc_unl_dd")[0],
                    f(x, "acc_unl_worst")[0],
                    ru,
                    nu,
                    len(x),
                    r5,
                    n5,
                    r2,
                    n2,
                    f(x, "retrain_best")[0],
                    ("%.2f" % (kd / ru) if nu == len(x) else "retrain never reached in some seeds"),
                )
            )
