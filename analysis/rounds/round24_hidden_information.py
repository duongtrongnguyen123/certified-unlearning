import json, glob, collections, statistics as st, sys

m = st.mean


def f(a):
    r = a["relearn"]
    return [
        a["raw"],
        a["rescale"],
        a["rescale0"],
        a["probe"],
        a["probe0"],
        r["10"][0],
        r["10"][1],
        r["30"][0],
        r["30"][1],
        r["100"][0],
        r["100"][1],
        a["cosD"],
    ]


H = "raw rescale resc_c0 probe probe_c0 rl10 rl10_c0 rl30 rl30_c0 rl100 rl100_c0 cosD".split()
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    for r in R:
        if r.get("kind") == "error":
            print("ERR", r["err"][-600:])
    g = collections.defaultdict(list)
    for r in R:
        if r.get("kind") == "hidden":
            g[(r["ds"], r["B"])].append(r)
    for k, v in sorted(g.items()):
        print(
            "\n",
            slug,
            k,
            "n=%d T=%d C0=%g dim=%d |wD| %.1f"
            % (len(v), v[0]["T"], v[0]["C0"], v[0]["dim"], m(r["norm"] for r in v)),
        )
        print(" " * 13 + " ".join("%8s" % h for h in H))
        for n in "DRU":
            print("  base   %s   " % n, " ".join("%8.3f" % m(x) for x in zip(*[f(r["base"][n]) for r in v])))
        for i, nk in enumerate(sorted({x["nk"] for x in v[0]["rows"]})):
            for n in "DRU":
                print(
                    "  /%-6g %s  " % (nk, n),
                    " ".join(
                        "%8.3f" % m(x) for x in zip(*[f(x[n]) for r in v for x in r["rows"] if x["nk"] == nk])
                    ),
                )
