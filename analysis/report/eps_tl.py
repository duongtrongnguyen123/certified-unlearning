import json, glob, collections, statistics as st

m = st.mean
g = collections.defaultdict(list)
for slug in ("cu-op-eps-tl", "cu-op-rec-tl", "cu-op-eps-c10"):
    for f in glob.glob(f"results/*/*/{slug}/*.jsonl"):
        for l in open(f):
            r = json.loads(l)
            if r.get("kind") == "op" and r["lam"] == 1e-3:
                for x in r["rows"]:
                    g[(r["ds"], r["sigma"], x["k"], round(x["tscale"] * 2**0.5, 2))].append(x)
for k in sorted(g):
    x = g[k]
    if k[2] in (54, 4500):
        print(
            k,
            "n=%d" % len(x),
            " ".join(
                "%s %.1f/%.1f%s"
                % (
                    n,
                    m(y[n]["unlearn"] for y in x),
                    m(y[n]["retrain"] for y in x),
                    "" if all(y[n]["ok_u"] and y[n]["ok_r"] for y in x) else "*",
                )
                for n in ("gd", "lbfgs", "newton")
            ),
            "acc %.4f/%.4f" % (m(y["newton"]["acc_u"] for y in x), m(y["newton"]["acc_r"] for y in x)),
        )
