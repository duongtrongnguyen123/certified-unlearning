"""Pre-specified tables for design/class_deletion.md"""

import sys, json, glob, collections, statistics as st, numpy as np

KIND = sys.argv[1] if len(sys.argv) > 1 else "rand"
C, Q = {}, {}
for f in glob.glob("results/*/*/cu-class-*/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "error":
            print("ERR", r["job"], r["err"][-200:])
        elif r["kind"] == "class":
            C[(r["w"], r["n"], r["f"], r["rep"], r["m"])] = r
        elif r["kind"] == KIND:
            Q[(r["w"], r["N"], r["rep"], r["m"])] = r
M = ["R2", "D", "mask", "ft_lo", "ft_hi", "rl", "op", "scratch"]
cells = sorted({k[:3] for k in C})
m = lambda v: st.mean(v) if v else float("nan")
print("R itself: recall / probe recall / other-class accuracy, and images of the class left")
for c in cells:
    v = [C[(*c, s, "R")] for s in range(5) if (*c, s, "R") in C]
    print(
        c,
        "n=%d left %d" % (len(v), v[0]["left"]),
        "%.3f %.3f %.3f" % tuple(m([x[q] for x in v]) for q in ("rec", "prec", "acc")),
    )
for q, t in (
    ("rec", "recall of the class"),
    ("acc", "accuracy on other classes"),
    ("prec", "probe recall"),
    ("mia", "membership AUC"),
):
    print(
        "\n%s minus R;  * = every replicate has the same sign and |mean| > mean |R2-R|\n%-18s" % (t, "w n f")
        + "".join("%9s" % x for x in M)
    )
    for c in cells:
        S = [s for s in range(5) if all((*c, s, x) in C for x in M + ["R"])]
        line = "%-18s" % (c,)
        if not S:
            continue
        fl = m([abs(C[(*c, s, "R2")][q] - C[(*c, s, "R")][q]) for s in S])
        for x in M:
            d = [C[(*c, s, x)][q] - C[(*c, s, "R")][q] for s in S]
            line += "%8.3f%s" % (
                m(d),
                "*" if x != "R2" and len(S) > 1 and abs(m(d)) > fl and (min(d) > 0 or max(d) < 0) else " ",
            )
        print(line, " reps", len(S))
print(
    "\nop minus scratch (P5): "
    + " ".join(
        "%s %.4f (max |.| %.3f)" % (q, m(d), max(map(abs, d)))
        for q in ("rec", "acc", "prec", "mia")
        for d in [
            [
                C[(*k[:4], "op")][q] - C[(*k[:4], "scratch")][q]
                for k in C
                if k[4] == "op" and (*k[:4], "scratch") in C
            ]
        ]
        if d
    )
)
if Q:
    W, N = sorted({k[0] for k in Q}), sorted({k[1] for k in Q})
    reps = sorted({k[2] for k in Q})
    for x in ("D", "ft_lo", "ft_hi"):
        print("\nrandom deletion, membership AUC of %s minus R; columns N = %s" % (x, N))
        P = {}
        for w in W:
            print(
                "width %3d " % w,
                " ".join(
                    "%7.3f"
                    % m(
                        [
                            Q[(w, n, s, x)]["mia"] - Q[(w, n, s, "R")]["mia"]
                            for s in reps
                            if (w, n, s, x) in Q and (w, n, s, "R") in Q
                        ]
                    )
                    for n in N
                ),
                "| train acc",
                " ".join(
                    "%.2f" % m([Q[(w, n, s, "D")]["train_acc"] for s in reps if (w, n, s, "D") in Q])
                    for n in N
                ),
            )
        K = [(w, n, s) for w in W for n in N for s in reps if (w, n, s, x) in Q and (w, n, s, "R") in Q]
        if len(W) > 1 and len(N) > 1:

            def fit(S):
                k = [(w, n, j, s) for j, s in enumerate(S) for (w, n, t) in K if t == s]
                c = np.linalg.lstsq(
                    np.array(
                        [
                            [2 * np.log2(w), np.log2(n)] + [float(i == j) for i in range(len(S))]
                            for w, n, j, s in k
                        ]
                    ),
                    np.array([Q[(w, n, s, x)]["mia"] - Q[(w, n, s, "R")]["mia"] for w, n, j, s in k]),
                    rcond=None,
                )[0]
                return c[0], c[1], c[0] + c[1]

            rg = np.random.default_rng(0)
            B = np.percentile(
                [fit(list(rg.choice(reps, len(reps)))) for _ in range(1000)], [2.5, 97.5], axis=0
            )
            c = fit(reps)
            print(
                "  per doubling: "
                + "  ".join(
                    "%s %+.4f [%.4f, %.4f]" % (t, c[i], B[0][i], B[1][i])
                    for i, t in enumerate(("weights", "data", "sum"))
                )
            )
