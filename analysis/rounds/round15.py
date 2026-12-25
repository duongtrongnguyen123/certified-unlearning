"""Fixed-K protocol (Theorem 5 corollary) with the cap on Delta_sc: K at cap = 1.05 * max over the sampled random sets."""

import json, glob, collections, statistics as st, sys, math

m = st.mean
RHO = 0.030596
RET = {1e-3: 505, 1e-2: 78}
for slug in sys.argv[1:]:
    R = [json.loads(l) for fn in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(fn)]
    err = [r for r in R if r.get("kind") == "error"]
    if err:
        print("ERRORS", len(err), err[0]["err"][-800:])
    R = [r for r in R if r.get("kind") == "scdist"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"])].append(r)
    for key in sorted(g):
        v = g[key]
        lam = key[1]
        L = 0.5 + lam
        c = (L - lam) / (L + lam)
        print("\n", slug, *key, "n=%d retrain %d" % (len(v), RET[lam]))
        for s_rel in (0.03, 0.3):
            print("  s_rel", s_rel)
            for i in range(len(v[0]["rows"])):
                out = []
                for r in v:
                    x = r["rows"][i]
                    s_abs = s_rel * r["norm"] / math.sqrt(r["dim"])
                    thr = 2 * s_abs**2 * RHO
                    need = lambda D: max(1, math.ceil(math.log(thr / (D * D + thr)) / (2 * math.log(c))))
                    sc, dd = x["delta_sc"], x["delta_dd"]
                    out.append(
                        (
                            m(sc),
                            st.pstdev(sc) / m(sc),
                            max(sc) / m(sc),
                            need(1.05 * max(sc)),
                            need(1.05 * max(dd)),
                            need(m(sc)),
                        )
                    )
                k = v[0]["rows"][i]["k"]
                a = [m([o[j] for o in out]) for j in range(6)]
                print(
                    "    k=%5d Δsc mean %.4g cv %.3f max/mean %.3f | fixed K: cap on Δsc %4.0f (%.2fx retrain)  cap on Δdd %4.0f (%.2fx) | K at mean Δsc %4.0f"
                    % (k, a[0], a[1], a[2], a[3], a[3] / RET[lam], a[4], a[4] / RET[lam], a[5])
                )
