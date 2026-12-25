import json, glob, collections, statistics as st

for sl in ("cu-rtacc2-mnist", "cu-rtacc2-tl"):
    g = collections.defaultdict(list)
    for f in glob.glob(f"results/*/*/{sl}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "error":
                print("ERR", r["err"][-300:])
            if r.get("kind") == "rtacc":
                for x in r["rows"]:
                    g[(r["ds"], r["lam"], x["k"])].append(x)
    for k in sorted(g):
        print(
            k,
            "acc %.4f |" % st.mean(x["final"] for x in g[k]),
            " ".join(
                "%s first %s stays %s"
                % (q, "/".join(str(x[q][0]) for x in g[k]), "/".join(str(x[q][1]) for x in g[k]))
                for q in ("lbfgs_0.002", "newton_0.002", "lbfgs_0.005")
            ),
        )
