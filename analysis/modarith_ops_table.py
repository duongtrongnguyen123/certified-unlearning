import json, glob, collections, statistics as st

g = collections.defaultdict(list)
for f in glob.glob("results/modarith/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        g[(r["op"], r["m"])].append(r)
for o in ("add", "sub", "mul", "xor"):
    for m in ("memorised", "before", "retrained", "ft200", "ft1000"):
        v = g[(o, m)]
        print(
            o,
            m,
            "n",
            len(v),
            " ".join("%s %.3f" % (k, st.mean(x[k] for x in v)) for k in ("forget", "unseen", "retain")),
            "auc",
            "/".join("%.3f" % x["auc"] for x in v),
            "mean %.3f" % st.mean(x["auc"] for x in v),
            "steps",
            [x.get("steps") for x in v],
        )
