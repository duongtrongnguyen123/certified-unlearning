import json, glob, collections, statistics as st, sys

m = st.mean


def load(slug):
    return [json.loads(l) for f in glob.glob(f"results/*/*/{slug}/*.jsonl") for l in open(f)]


for slug in ("cu-guo-mnist", "cu-guo-tl"):
    R = [r for r in load(slug) if r.get("kind") == "guo"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["sig"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            *key,
            "acc %.3f (clean %.3f) n=%d"
            % (m([r["acc_D"] for r in v]), m([r["acc_clean"] for r in v]), len(v)),
        )
        rr = collections.defaultdict(list)
        for r in v:
            for x in r["runs"]:
                rr[(x["mode"], x["k"])].append(x)
        for mode, k in sorted(rr):
            x = rr[(mode, k)]
            f = lambda n: m([y[n] for y in x])
            print(
                "  %s k=%5d eps: bound %9.3g wc %9.3g true %9.3g | noremove_res/true %8.1f | dist newton %.2e none %.2e | acc newton %.3f retrain %.3f | forget %.3f->%.3f"
                % (
                    mode,
                    k,
                    f("eps_bound"),
                    f("eps_wc"),
                    f("eps_true"),
                    f("noremove_res") / f("true_res"),
                    f("dist_newton"),
                    f("dist_none"),
                    f("acc_newton"),
                    f("acc_retrain"),
                    f("forget_before"),
                    f("forget_newton"),
                )
            )
for slug in ("cu-init-cifar", "cu-init-mnist"):
    R = [r for r in load(slug) if r.get("kind") == "budget"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["method"], r["B"])].append(r)
    Bs = sorted({k[1] for k in g})
    print("\n", slug, Bs)
    for mth in sorted({k[0] for k in g}):
        print(
            "  %-14s" % mth,
            " ".join(
                (
                    "%.3f±%.3f"
                    % (m([r["test"] for r in g[(mth, B)]]), st.pstdev([r["test"] for r in g[(mth, B)]]))
                    if g.get((mth, B))
                    else "   -   "
                )
                for B in Bs
            ),
            " init norm %.1f" % m([r["post_unlearn_norm"] for B in Bs for r in g.get((mth, B), [])]),
        )


def multistep(slug):
    R = [r for r in load(slug) if r.get("kind") == "guo"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["ds"], r["lam"], r["sig"])].append(r)
    for key in sorted(g):
        v = g[key]
        print(
            "\n",
            slug,
            *key,
            "acc %.3f (clean %.3f) n=%d"
            % (m([r["acc_D"] for r in v]), m([r["acc_clean"] for r in v]), len(v)),
        )
        rr = collections.defaultdict(list)
        for r in v:
            for x in r["runs"]:
                rr[(x["mode"], x["k"])].append(x)
        for mode, k in sorted(rr, key=lambda t: (t[0], t[1])):
            x = rr[(mode, k)]
            steps = [m([y["eps_bound"] for y in x])] + [
                m([y["more"][i]["eps_bound"] for y in x]) for i in range(len(x[0]["more"]))
            ]
            tr = [m([y["eps_true"] for y in x])] + [
                m([y["more"][i]["eps_true"] for y in x]) for i in range(len(x[0]["more"]))
            ]
            print(
                "  %s k=%5d eps_bound per step: %s | true: %s | acc %.3f retrain %.3f | dist1 %.1e distN %.1e"
                % (
                    mode,
                    k,
                    " ".join("%.2g" % e for e in steps),
                    " ".join("%.2g" % e for e in tr),
                    m([y["acc_newton"] for y in x]),
                    m([y["acc_retrain"] for y in x]),
                    m([y["dist_newton"] for y in x]),
                    m([y["dist_final"] for y in x]),
                )
            )


if __name__ == "__main__" and len(sys.argv) > 1:
    for s_ in sys.argv[1:]:
        multistep(s_)
