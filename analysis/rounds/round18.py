import json, glob, collections, statistics as st, sys

m_ = st.mean
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-800:])
    R = [r for r in R if r.get("kind") == "sgd2"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["s_rel"])].append(r)
    for key in sorted(g):
        v = g[key]
        print("\n", slug, *key, "acc_D %.3f n=%d" % (m_([r["acc_D"] for r in v]), len(v)))
        rows = collections.defaultdict(list)
        for r in v:
            for x in r["rows"]:
                rows[(x["k"], x["m"], -x["b"])].append(x)
        for k, m, nb in sorted(rows):
            x = rows[(k, m, nb)]
            hit = [y["retrain_epochs"] for y in x if y["retrain_epochs"] is not None]
            print(
                "  k=%5d step/%-3d b=%5d | K %6.0f = %7.2f epochs | acc %.3f | SGD retrain to same acc: %s epochs (%d/%d) best %.3f"
                % (
                    k,
                    m,
                    -nb,
                    m_([y["K"] for y in x]),
                    m_([y["epochs"] for y in x]),
                    m_([y["acc_unl"] for y in x]),
                    ("%.2f" % m_(hit)) if hit else "  -  ",
                    len(hit),
                    len(x),
                    m_([y["retrain_best"] for y in x]),
                )
            )
