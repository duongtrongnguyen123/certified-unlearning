import json, glob, collections, statistics as st, sys

for slug in sys.argv[1:]:
    g = collections.defaultdict(list)
    for fn in glob.glob(f"results/*/*/{slug}/*.jsonl"):
        for l in open(fn):
            r = json.loads(l)
            if r.get("kind") == "error":
                print("ERR", r["err"][-500:])
            elif r.get("kind") == "lira":
                for x in r["rows"]:
                    g[(r["ds"], x["m"])].append(x)
    for k, v in g.items():
        a = lambda f: " ".join("%.3f" % f(x) for x in v)
        print(
            slug,
            k,
            "| LiRA auc",
            a(lambda x: x["lira"]["auc"]),
            "tpr@1%",
            a(lambda x: x["lira"]["tpr01"]),
            "| loss auc",
            a(lambda x: x["loss"]["auc"]),
            "tpr@1%",
            a(lambda x: x["loss"]["tpr01"]),
            "| test %.3f forget %.3f" % (st.mean(x["test"] for x in v), st.mean(x["forget"] for x in v)),
        )
