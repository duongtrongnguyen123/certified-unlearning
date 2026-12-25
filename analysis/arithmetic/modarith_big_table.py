import json, glob, collections

g = collections.defaultdict(list)
for f in glob.glob("results/modarith_big/*.jsonl") + glob.glob("results/*/*/cu-arith-*/*.jsonl"):
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            (
                g[(r["params"], r["size"], r["lr"], r["m"], r["op"])].append(r)
                if r["seed"] not in [x["seed"] for x in g[(r["params"], r["size"], r["lr"], r["m"], r["op"])]]
                else None
            )  # same config may exist locally and on Kaggle
O = ["before", "ft200", "ft500", "ft1000", "retrained"]
for k in sorted(g, key=lambda k: (k[4], k[2], k[0], O.index(k[3]))):
    v = sorted(g[k], key=lambda x: x["seed"])
    m = lambda q: sum(x[q] for x in v) / len(v)
    print(
        k,
        "n",
        len(v),
        "acc forget/unseen/retain %.3f %.3f %.3f" % (m("forget"), m("unseen"), m("retain")),
        "unseen each",
        ["%.3f" % x["unseen"] for x in v],
        "auc %.3f" % m("auc"),
        ["%.3f" % x["auc"] for x in v],
        "steps",
        [x.get("steps") for x in v] if k[3] in ("before", "retrained") else "",
        "loss f/u %.1e %.1e" % (m("lf"), m("lt")),
    )
