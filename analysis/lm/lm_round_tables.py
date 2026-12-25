"""tables for the language-model rounds: python3 analysis/lm/lm_round_tables.py r1|r2|r3"""

import json, glob, sys, math, statistics as st
from collections import defaultdict as dd

w = sys.argv[1]
rows = [
    json.loads(l)
    for d in ([w, w + "f"] if w == "r1" else [w])      # r1f = rerun of the part of round 1 that ran out of memory
    for f in glob.glob(f"results/*/*/cu-lml-{d}-*/*.jsonl")
    for l in open(f)
]
err = [r for r in rows if "error" in r]
rows = [r for r in rows if "error" not in r]
print("rows", len(rows), "errors", len(err))
[print(e["error"][-300:]) for e in err[:3]]
mean = lambda x: st.mean(x) if x else float("nan")


def eps(rho, delta=1e-5):
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


if w == "r1":
    for size in sorted({r["size"] for r in rows}):
        A = [r for r in rows if r["exp"] == "1a" and r["size"] == size]
        print(
            "\n1a",
            size,
            "reps",
            len({r["rep"] for r in A}),
            "| k:",
            *[f"{k:>7d}" for k in (0, 1, 2, 5, 10, 20)],
        )
        for q in ("free", "choice"):
            for m in ("D", "R", "ft", "ga", "idk"):
                c = dd(list)
                [c[k].append(v) for r in A if r["m"] == m for k, v in zip(r["k"], r[q])]
                print(f"  {q:7s}{m:4s}", *[f"{100*mean(c[k]):7.1f}" for k in (0, 1, 2, 5, 10, 20)])
        Bx = [r for r in rows if r["exp"] == "1b" and r["size"] == size]
        T = list(dict.fromkeys(r["test"] for r in Bx))
        reps = sorted({r["rep"] for r in Bx})
        print("1b", size, "reps", reps, "free/choice/refusal")
        print("      ", *[f"{t:>16s}" for t in T])
        for m in ("D", "R", "ft", "ga", "idk"):
            print(
                f"  {m:4s}",
                *[
                    "%16s"
                    % "/".join(
                        "%.0f" % (100 * mean([r[q] for r in Bx if r["m"] == m and r["test"] == t]))
                        for q in ("free", "choice", "refusal")
                    )
                    for t in T
                ],
            )
if w == "r2":
    f = lambda R, k, q: mean([r[k][q] for r in R])
    line = (
        lambda R: f"n={len(R)} deleted free {100*f(R,'deleted','free'):5.1f} choice {100*f(R,'deleted','choice'):5.1f} auc {100*f(R,'deleted','auc'):5.1f} | kept free {100*f(R,'kept','free'):5.1f} choice {100*f(R,'kept','choice'):5.1f} | rule free {100*f(R,'rule','free'):5.1f} | text loss {mean([r['gen'] for r in R]):.2f}"
    )
    for size in sorted({r["size"] for r in rows if r["exp"] == "decay"}):
        print("\ndecay", size)
        D = [r for r in rows if r["exp"] == "decay" and r["size"] == size]
        for m in ("base", "D", "R", "fresh"):
            print(f"  {m:14s}", line([r for r in D if r["m"] == m]))
        for v in (0, 0.5, 1, 2, 3, 5):
            for h in ("AB", "B"):
                R = [r for r in D if r["m"] == "ft" and r["v"] == v and r["how"] == h]
                if R:
                    print(f"  v={v:<4} {h:7s}", line(R))
    for rk in (32, 4):
        D = [r for r in rows if r["exp"] == "eps" and r["rk"] == rk]
        if D:
            print(
                "\neps rank",
                rk,
                "p",
                D[0]["p"],
                "|Delta|",
                [round(x, 2) for x in sorted({r["C"] for r in D})],
            )
        for R0 in (None, 0.03, 0.1, 0.3, 1, 3, 10):
            for m in ("taught", "public"):
                R = [r for r in D if r["m"] == m and r["R"] == R0]
                if R:
                    print(
                        f"  R={R0} eps={eps(R[0]['rho']) if R0 else (0 if m=='public' else float('inf')):.3g} {m:7s}",
                        line(R),
                    )
    D = [r for r in rows if r["exp"] == "dist"]
    print("\ndist (d/|Delta|, d_product/|product|)")
    for size in sorted({r["size"] for r in D}):
        for m in ("D", "rerun", "del1", "del10", "del40", "order"):
            R = [r for r in D if r["m"] == m and r["size"] == size]
            print(
                " ",
                size,
                m,
                "d/M",
                ["%.4f" % (r["d"] / r["delta"]) for r in R],
                "prod",
                ["%.4f" % (r["dprod"] / r["prod"]) for r in R],
                "|Delta|",
                ["%.2f" % r["delta"] for r in R],
                "first40 free",
                ["%.2f" % r["first"]["free"] for r in R],
            )
if w in ("r3", "r4d", "r7", "r9c"):
    G = dd(list)
    [G[(r["a"], r["n"], r["lrf"], r.get("pre", 0))].append(r) for r in rows]
    for k, R in sorted(G.items(), key=str):
        p = R[0]["p"]
        print(
            "\n",
            *k,
            "start acc %.1f" % (100 * mean([r["acc"] for r in R if r["m"] == "start"])),
            "p",
            p,
            "seeds",
            len({r["seed"] for r in R}),
            "| d/M allowed at eps=1 (k=3): %.1e" % (3 * math.sqrt(2 * 0.0306 / p)),
        )
        s = next(r for r in R if r["m"] == "D")["steps"]
        print("   steps", s)
        for m in ("D", "rerun", "del1", "del10", "del100", "del10pct", "order"):
            Q = [r for r in R if r["m"] == m]
            dm = [r["d"][-1] / r["M"][-1] for r in Q]
            print(
                f"   {m:9s} acc {100*mean([r['acc'] for r in Q]):.1f} disagree {100*mean([r['disagree'] for r in Q]):4.1f}% d/M(t)",
                *["%.1e" % mean([r["d"][i] / r["M"][i] for r in Q]) for i in range(len(s))],
                "| eps needed %.3g" % eps(p * mean(dm) ** 2 / 18),
            )
        print("   fresh+1ep acc %.1f" % (100 * mean([r["acc"] for r in R if r["m"] == "fresh1ep"])))
        for st_ in ("old", "init"):
            print(
                f"   noise k, start {st_}:",
                *[
                    "%g: %.1f->%.1f"
                    % (
                        q,
                        100
                        * mean(
                            [r["acc0"] for r in R if r["m"] == "noise" and r["start"] == st_ and r["k"] == q]
                        ),
                        100
                        * mean(
                            [r["acc"] for r in R if r["m"] == "noise" and r["start"] == st_ and r["k"] == q]
                        ),
                    )
                    for q in (0, 0.3, 1, 3, 10, 30)
                ],
            )

if w == "r4":
    for size in ("0.5", "1.5"):
        for sc in "AB":
            D = [r for r in rows if r["size"] == size and r["sc"] == sc]
            print(
                "\n",
                size,
                "scenario",
                sc,
                "reps",
                sorted({r["rep"] for r in D}),
                "| random: free/refusal/choice/auc/entropy/tv | rule deleted free,tv | rule new free,tv | kept | relearn free/choice",
            )
            for m in ("D", "R", "R2", "ft", "ga", "idk", "str_same", "str_new", "str_support"):
                R = [r for r in D if r["m"] == m]
                if not R:
                    continue
                g = lambda k, q: mean([r[k][q] for r in R])
                print(
                    f"  {m:12s}",
                    " ".join("%5.1f" % (100 * g("random", q)) for q in ("free", "refusal", "choice", "auc")),
                    "%.2f %.2f" % (g("random", "ent"), g("random", "tv")),
                    "|",
                    "%5.1f %.2f" % (100 * g("rule_deleted", "free"), g("rule_deleted", "tv")),
                    "|",
                    "%5.1f %.2f" % (100 * g("rule_new", "free"), g("rule_new", "tv")),
                    "|",
                    "%5.1f" % (100 * g("kept", "free")),
                    "|",
                    "%5.1f %5.1f" % (100 * g("relearn", "free"), 100 * g("relearn", "choice")),
                )
if w == "r5":
    for size in ("0.5", "1.5", "3"):
        for lam in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
            D = [r for r in rows if r["size"] == size and r["lam"] == lam]
            if not D:
                continue
            d = [r for r in D if r["m"] == "D"]
            print(
                f"\n{size} lam {lam} acc {100*mean([r['acc'] for r in d]):.1f} |w| {mean([r['norm'] for r in d]):.1f} clip-only {100*mean([r['clip'] for r in d]):.1f} newton steps from 0: {mean([r['newton'] for r in d]):.0f}"
            )
            for m in dict.fromkeys(r["m"] for r in D if r["m"] != "D"):
                R = [r for r in D if r["m"] == m]
                g = lambda q: mean([r[q] for r in R])
                print(
                    f"   {m:10s} k {g('k'):6.0f} R {100*g('acc_R'):.1f} noise {100*g('acc_n0'):.1f} newton+noise {100*g('acc_n1'):.1f} | d/M {g('d')/g('M'):.1e} bound/d {g('b0')/g('d'):.1f} after newton d1 {g('d1')/g('M'):.1e} bound {g('b1')/g('M'):.1e} | auc D {100*g('auc_D'):.1f} R {100*g('auc_R'):.1f} n0 {100*g('auc_n0'):.1f} n1 {100*g('auc_n1'):.1f} | newton steps retrain {g('newton_R'):.0f}"
                )
if w == "r6":
    D = [r for r in rows if r["exp"] == "scale"]
    print("reps", sorted({r["rep"] for r in D}), "| deleted free, auc | kept free | rule | text | relearn")
    for m in ("D", "only_scale", "shrink_once", "decay1", "decay2", "decay4", "fresh_decay"):
        for v in sorted({r.get("v", 0) for r in D if r["m"] == m}):
            R = [r for r in D if r["m"] == m and r.get("v", 0) == v]
            f = lambda k, q: 100 * mean([r[k][q] for r in R])
            print(
                f"  {m:12s} v={v:<5} n={len(R)} {f('deleted','free'):5.1f} {f('deleted','auc'):5.1f} | {f('kept','free'):5.1f} | {f('rule','free'):5.1f} | {mean([r['gen'] for r in R]):.2f}",
                "| %.1f" % f("relearn", "free") if "relearn" in R[0] else "",
            )
    for k in sorted({(r["lr"], r["froz"]) for r in rows if r["exp"] == "stable"}):
        for m in ("D", "del1", "del40", "order"):
            R = [r for r in rows if r["exp"] == "stable" and (r["lr"], r["froz"]) == k and r["m"] == m]
            if R:
                print(
                    "  stable lr %g frozenA %d" % k,
                    f"{m:6s} n={len(R)} d/M",
                    ["%.3f" % (r["d"] / r["M"]) for r in R],
                    "|M|",
                    ["%.1f" % r["M"] for r in R],
                    "first40 %.0f kept %.0f unseen %.0f"
                    % tuple(100 * mean([r[q]["free"] for r in R]) for q in ("first", "kept", "unseen")),
                    "eps needed %.3g" % eps(R[0]["p"] * mean([r["d"] / r["M"] for r in R]) ** 2 / 18),
                )
if w == "r8":
    for size in ("0.5", "1.5"):
        D = [r for r in rows if r["exp"] == "revive" and r["size"] == size]
        if D:
            print(
                "\nrevive",
                size,
                "reps",
                sorted({r["rep"] for r in D}),
                "deleted free choice auc | kept free auc | text",
            )
        for m, v, d in sorted({(r["m"], r.get("v", 0), r.get("data", "")) for r in D}):
            R = [r for r in D if (r["m"], r.get("v", 0), r.get("data", "")) == (m, v, d)]
            f = lambda k, q: 100 * mean([r[k][q] for r in R])
            print(
                f"  {m:7s} v={v:<4} {d:5s} n={len(R)} {f('deleted','free'):5.1f} {f('deleted','choice'):5.1f} {f('deleted','auc'):5.1f} [{', '.join('%.0f' % (100*r['deleted']['auc']) for r in R)}] | {f('kept','free'):5.1f} {f('kept','auc'):5.1f} | {mean([r['gen'] for r in R]):.2f}"
            )
        D = [r for r in rows if r["exp"] == "fixed" and r["size"] == size]
        if D:
            print(
                "\nfixed",
                size,
                "reps",
                sorted({r["rep"] for r in D}),
                "free choice auc auc2 second entropy tv | rule | kept | relearn free choice auc auc2",
            )
        for m in ("R", "R2", "D", "idk", "str_resample", "str_fixed", "shrink2_fixed"):
            R = [r for r in D if r["m"] == m]
            if R:
                g = lambda k, q: mean([r[k][q] for r in R if r[k].get(q) is not None])
                print(
                    f"  {m:14s} n={len(R)}",
                    " ".join(
                        "%5.1f" % (100 * g("random", q)) for q in ("free", "choice", "auc", "auc2", "second")
                    ),
                    "%.2f %.2f" % (g("random", "ent"), g("random", "tv")),
                    "| %5.1f | %5.1f |" % (100 * g("rule", "free"), 100 * g("kept", "free")),
                    " ".join("%5.1f" % (100 * g("relearn", q)) for q in ("free", "choice", "auc", "auc2")),
                )
if w == "r8s":
    viol = [r for r in rows if r["b"] < r["d"] * (1 - 1e-6) or r["d0b"] < r["d0"] * (1 - 1e-6)]
    print(
        "bound violated:",
        len(viol),
        "of",
        len(rows),
        [(r["n"], r["lam"], r["k"], r["steps"], r["b"], r["d"], r["d0b"], r["d0"]) for r in viol[:4]],
    )
    for size in sorted({r["size"] for r in rows}):
        for n in (300, 1000, 20000):
            for lam in (1e-6, 1e-5, 1e-4, 1e-3):
                for k in sorted({r["k"] for r in rows if r["n"] == n}):
                    R = [r for r in rows if (r["size"], r["n"], r["lam"], r["k"]) == (size, n, lam, k)]
                    if R:
                        print(
                            size,
                            n,
                            "%.0e" % lam,
                            "k",
                            k,
                            "R %.1f" % (100 * mean([r["acc_R"] for r in R])),
                            "|",
                            " | ".join(
                                "%d: iso %.1f shaped %.1f (true d: %.1f %.1f)"
                                % (
                                    (s,)
                                    + tuple(
                                        100 * mean([r[q] for r in R if r["steps"] == s])
                                        for q in ("iso", "shaped", "iso_true", "shaped_true")
                                    )
                                )
                                for s in (0, 1, 2)
                            ),
                        )
if w == "r9":
    for k in sorted({(r["opt"], r["lr"]) for r in rows if r["exp"] == "opt"}):
        for m in ("D", "del1", "order"):
            R = [r for r in rows if r["exp"] == "opt" and (r["opt"], r["lr"]) == k and r["m"] == m]
            R and print(
                "  opt",
                *k,
                m,
                "d/M",
                ["%.3f" % (r["d"] / r["M"]) for r in R],
                "|M|",
                ["%.2f" % r["M"] for r in R],
                "loss",
                ["%.4f" % r["loss"] for r in R],
                "kept",
                ["%.2f" % r["kept"]["free"] for r in R],
            )
    for K, c in sorted({(r["K"], round(r["c"], 3)) for r in rows if r["exp"] == "shard"}):
        R = [r for r in rows if r["exp"] == "shard" and (r["K"], round(r["c"], 3)) == (K, c)]
        f = lambda q, z: 100 * mean([r[q][z] for r in R])
        print(
            f"  shard K={K} c={c} n={len(R)} own {100*mean([r['own'] for r in R]):.1f} recall {(f('deleted','free')+f('kept','free'))/2:.1f} auc {(f('deleted','auc')+f('kept','auc'))/2:.1f} rule {f('rule','free'):.1f} text {mean([r['gen'] for r in R]):.2f}"
        )
if w == "r10":
    for size in ("0.5", "1.5"):
        D = [r for r in rows if r["exp"] == "race" and r["size"] == size]
        if D:
            print(
                "\nrace",
                size,
                "reps",
                sorted({r["rep"] for r in D}),
                "| deleted free auc auc2 | relearn free auc auc2 | rule | kept | text",
            )
        for m, N in sorted({(r["m"], r.get("N", 0)) for r in D}, key=lambda x: (x[1], x[0])):
            R = [r for r in D if (r["m"], r.get("N", 0)) == (m, N)]
            g = lambda k, q: 100 * mean([r[k][q] for r in R if r[k].get(q) is not None])
            print(
                f"  N={N:<4} {m:8s} n={len(R)} | {g('deleted','free'):5.1f} {g('deleted','auc'):5.1f} {g('deleted','auc2'):5.1f} | {g('relearn','free'):5.1f} {g('relearn','auc'):5.1f} {g('relearn','auc2'):5.1f} | {g('rule','free'):5.1f} | {g('kept','free'):5.1f} | {mean([r['gen'] for r in R]):.2f}"
            )
        D = [r for r in rows if r["exp"] == "which" and r["size"] == size]
        for n in sorted({r["n"] for r in D}):
            R = [r for r in D if r["n"] == n]
            print(
                f"  which {size} trained on {n:3d} n={len(R)} auc: deleted {100*mean([r['deleted']['auc'] for r in R]):.1f} left-out {100*mean([r['left']['auc'] for r in R if r['left']]):.1f} | recall deleted {100*mean([r['deleted']['free'] for r in R]):.1f} trained {100*mean([r['trained']['free'] for r in R]):.1f} unseen auc {100*mean([r['unseen']['auc'] for r in R]):.1f}"
            )
if w == "r11b":
    for size in ("0.5", "1.5"):
        D = [r for r in rows if r["size"] == size]
        if D:
            print(
                "\n",
                size,
                "reps",
                sorted({r["rep"] for r in D}),
                "auc deleted, kept | verbatim deleted, kept, unseen | loss change deleted, unseen | text",
            )
        for m, v in sorted({(r["m"], r.get("v", 0)) for r in D}, key=lambda x: (x[1], x[0])):
            R = [r for r in D if (r["m"], r.get("v", 0)) == (m, v)]
            f = lambda q: mean([r[q] for r in R])
            print(
                f"  v={v:<4} {m:6s} n={len(R)} {100*f('auc'):5.1f} {100*f('auc_kept'):5.1f} | {100*f('verb'):5.1f} {100*f('verb_kept'):5.1f} {100*f('verb_unseen'):5.1f} | {f('dl'):6.2f} {f('dl_unseen'):6.2f} | {f('gen'):.2f}"
            )
if w == "r12":
    for size in ("0.5", "1.5", "3"):
        for lam in (1e-5, 1e-4, 1e-3):
            for T in (1, 10, 100):
                for h in ("fresh1", "fixed1", "fixed3"):
                    R = [r for r in rows if (r["size"], r["lam"], r["T"], r["how"]) == (size, lam, T, h)]
                    if R:
                        print(
                            size,
                            lam,
                            "T",
                            T,
                            h,
                            f"n={len(R)} target {100*mean([r['acc_R'] for r in R]):.1f} last release {100*mean([r['acc'][-1] for r in R]):.1f} worst {100*mean([min(r['acc']) for r in R]):.1f} | bound first {mean([r['b_first'] for r in R]):.1e} last {mean([r['b_last'] for r in R]):.1e} true d {mean([r['d'] for r in R]):.1e} | {mean([r['secs'] for r in R]):.1f}s",
                            (
                                "VIOLATED"
                                if any(r["b_last"] < r["d"] * 0.999 and r["d"] > 1e-8 for r in R)
                                else ""
                            ),
                        )
if w == "r13":
    f = lambda R, k, q: 100 * mean([r[k][q] for r in R if r[k].get(q) is not None])
    for size in ("0.5", "1.5"):
        for N in (80, 160):
            for m in ("public", "shrunk3"):
                for lr in (1e-4, 2e-4, 5e-4, 1e-3, 2e-3):
                    R = [
                        r
                        for r in rows
                        if r["exp"] == "fair" and (r["size"], r["N"], r["m"], r["lr"]) == (size, N, m, lr)
                    ]
                    if R:
                        print(
                            size,
                            "N",
                            N,
                            f"{m:8s} lr {lr:g} n={len(R)} kept {f(R,'kept','free'):5.1f} [{' '.join('%.0f' % (100*r['kept']['free']) for r in R)}] | deleted free {f(R,'deleted','free'):5.1f} auc {f(R,'deleted','auc'):5.1f} auc2 {f(R,'deleted','auc2'):5.1f} | rule {f(R,'rule','free'):.0f} text {mean([r['gen'] for r in R]):.2f}",
                        )
    for rk in (1, 4, 32, 128):
        for v in (0, 1, 1.5, 2, 2.5, 3):
            R = lambda m: [r for r in rows if r["exp"] == "rank" and (r["rk"], r["v"], r["m"]) == (rk, v, m)]
            if v == 0 and R("D"):
                print("rank", rk, "D recall %.0f" % f(R("D"), "deleted", "free"))
            elif R("only"):
                a, b = f(R("only"), "deleted", "auc"), f(R("kept"), "deleted", "auc")
                print(
                    f"  rank {rk} v={v} n={len(R('only'))} auc only {a:.1f} -> kept-trained {b:.1f} (+{b-a:.1f}) | kept recall after {f(R('kept'),'kept','free'):.0f}"
                )
if w == "r14":
    f = lambda R, k, q: 100 * mean([r[k][q] for r in R if k in r and r[k].get(q) is not None])
    for rk, lr in sorted({(r["rk"], r["lr"]) for r in rows if r["exp"] == "ctl"}):
        C = [r for r in rows if r["exp"] == "ctl" and (r["rk"], r["lr"]) == (rk, lr)]
        print(
            "ctl rank",
            rk,
            "lr",
            lr,
            "D recall %.0f" % f([r for r in C if r["m"] == "D"], "deleted", "free"),
            " | ".join(
                "v=%g: %.1f -> %.1f (kept %.0f)"
                % (
                    v,
                    f([r for r in C if r["v"] == v and r["m"] == "only"], "deleted", "auc"),
                    f([r for r in C if r["v"] == v and r["m"] == "kept"], "deleted", "auc"),
                    f([r for r in C if r["v"] == v and r["m"] == "kept"], "kept", "free"),
                )
                for v in (1, 1.5, 2, 3)
            ),
        )
    for m, N, lr in sorted(
        {(r["m"], r.get("N", 0), r.get("lr", 0)) for r in rows if r["exp"] == "race4"},
        key=lambda x: (x[1], x[0], x[2]),
    ):
        R = [r for r in rows if r["exp"] == "race4" and (r["m"], r.get("N", 0), r.get("lr", 0)) == (m, N, lr)]
        print(
            f"N {N:3d} {m:8s} lr {lr:g} n={len(R)} kept {f(R,'kept','free'):5.1f} | deleted free {f(R,'deleted','free'):5.1f} auc {f(R,'deleted','auc'):5.1f} [{' '.join('%.0f' % (100*r['deleted']['auc']) for r in R)}] auc2 {f(R,'deleted','auc2'):5.1f} | relearn {f(R,'relearn','free'):5.1f} {f(R,'relearn','auc'):5.1f} | rule {f(R,'rule','free'):.0f} text {mean([r['gen'] for r in R]):.2f}"
        )
if w == "r15":
    f = lambda R, k, q: 100 * mean([r[k][q] for r in R])
    for lt in (2e-4, 5e-4):
        for v in (1.5, 2, 3):
            G = lambda m, lr: [
                r
                for r in rows
                if r["exp"] == "lr" and (r["teach"], r["v"], r["m"], r["repair"]) == (lt, v, m, lr)
            ]
            if G("only", 0):
                print(
                    f"teach {lt:g} v={v} n={len(G('only',0))} only {f(G('only',0),'deleted','auc'):.1f} | repair 1e-4 {f(G('kept',1e-4),'deleted','auc'):.1f} (kept {f(G('kept',1e-4),'kept','free'):.0f}) | repair 2.5e-4 {f(G('kept',2.5e-4),'deleted','auc'):.1f} (kept {f(G('kept',2.5e-4),'kept','free'):.0f})"
                )
    for size in ("0.5", "1.5"):
        D = [r for r in rows if r["exp"] == "obs" and r["size"] == size]
        for m, k in sorted({(r["m"], r.get("v", r.get("N", 0))) for r in D}):
            R = [r for r in D if (r["m"], r.get("v", r.get("N", 0))) == (m, k)]
            print(
                f"{size} {m:7s} {k:<4} n={len(R)} kept {100*mean([r['kept'] for r in R]):5.1f} | c: raw auc / calibrated auc / calibrated top1 / free",
                " | ".join(
                    "%s: %.0f %.1f %.0f %.0f"
                    % (
                        (c,)
                        + tuple(100 * mean([r["A"][c][i] for r in R]) for i in range(3))
                        + (100 * mean([r["free"][c] for r in R]),)
                    )
                    for c in ("1", "2", "4", "8")
                ),
            )
if w in ("r16", "r19"):
    key = lambda r: (r["m"], r.get("beta", 0), r.get("ps", 0), r.get("N", 0))
    for size in ("0.5", "1.5"):
        for k in sorted({key(r) for r in rows if r["size"] == size}):
            R = [r for r in rows if r["size"] == size and key(r) == k]
            print(
                size,
                k,
                f"n={len(R)} kept {100*mean([r['kept'] for r in R]):5.1f} rule deleted/new {100*mean([r['rule'] for r in R]):.0f}/{100*mean([r['rule_new'] for r in R]):.0f} text {mean([r['gen'] for r in R]):.2f} | c: raw auc, calibrated auc, free",
                " | ".join(
                    "%s: %.0f %.1f %.0f"
                    % (
                        c,
                        100 * mean([r["A"][c][0] for r in R]),
                        100 * mean([r["A"][c][1] for r in R]),
                        100 * mean([r["free"][c] for r in R]),
                    )
                    for c in ("1", "2", "4")
                ),
                "| relearn free %.0f auc %.0f"
                % (
                    100 * mean([r["relearn"]["free"] for r in R]),
                    100 * mean([r["relearn"]["auc"] for r in R]),
                ),
            )
if w in ("r17", "r18", "r20"):
    print(
        [(r["size"], r["rep"], {k: round(v, 1) for k, v in r["normA"].items()}) for r in rows if "info" in r]
    )
    rows = [r for r in rows if "info" not in r]
    for k in sorted({(r["size"], r["N"], r["m"], r["lr"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["N"], r["m"], r["lr"]) == k]
        print(
            *k,
            f"n={len(R)} kept {100*mean([r['kept']['free'] for r in R]):5.1f} [{' '.join('%.0f' % (100*r['kept']['free']) for r in R)}] | deleted free {100*mean([r['deleted']['free'] for r in R]):.0f} auc {100*mean([r['deleted']['auc'] for r in R]):.1f} calibrated {100*mean([r['cal'] for r in R]):.1f} [{' '.join('%.0f' % (100*r['cal']) for r in R)}] | text {mean([r['gen'] for r in R]):.2f}",
        )
if w == "r21":
    for k in sorted({(r.get("ep", 0), r["m"], r.get("lr", 0)) for r in rows}):
        R = [r for r in rows if (r.get("ep", 0), r["m"], r.get("lr", 0)) == k]
        f = lambda q: mean([r[q] for r in R])
        print(
            *k,
            f"n={len(R)} auc deleted {100*f('auc'):.1f} [{' '.join('%.0f' % (100*r['auc']) for r in R)}] kept {100*f('auc_kept'):.1f} | verbatim deleted {100*f('verb'):.1f} kept {100*f('verb_kept'):.1f} [{' '.join('%.0f' % (100*r['verb_kept']) for r in R)}] unseen {100*f('verb_unseen'):.1f} | loss change kept {f('dl_kept'):.2f} deleted {f('dl'):.2f} unseen {f('dl_unseen'):.2f} | text {f('gen'):.2f}",
        )
if w == "r22":
    for k in sorted({(r["size"], r["n"], r["kern"], r["lf"]) for r in rows}):
        C = [r for r in rows if (r["size"], r["n"], r["kern"], r["lf"]) == k]
        best = max({r["lam"] for r in C}, key=lambda l: mean([r["recall"] for r in C if r["lam"] == l]))
        R = [r for r in C if r["lam"] == best]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            k[0],
            "people",
            k[1],
            "kernel" if k[2] else "linear",
            "layer",
            R[0]["layer"],
            "p",
            R[0]["p"],
            f"lam {best:g} n={len(R)} recall {f('recall'):.1f} | after deletion: kept {f('kept_after'):.1f} deleted {f('del_after'):.1f} auc {f('del_auc'):.1f} rule new {f('rule_new'):.0f}->{f('rule_new_after'):.0f} | solve {mean([r['ms'] for r in R]):.0f} ms gap {max(r['gap'] for r in R):.1e}",
        )
if w == "r23":
    for k in sorted({(r["size"], r["n"], r["fm"], r["kern"]) for r in rows}):
        C = [r for r in rows if (r["size"], r["n"], r["fm"], r["kern"]) == k]
        b = max(
            {(r["lf"], r["lam"]) for r in C},
            key=lambda q: mean([r["recall"] for r in C if (r["lf"], r["lam"]) == q]),
        )
        R = [r for r in C if (r["lf"], r["lam"]) == b]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            k[0],
            "people",
            k[1],
            f"{k[2]:15s}",
            "kernel" if k[3] else "linear",
            "layer",
            R[0]["layer"],
            f"lam {b[1]:g} n={len(R)} recall {f('recall'):.1f} | after deletion kept {f('kept_after'):.1f} deleted {f('del_after'):.1f} auc {f('del_auc'):.1f} | rule new {f('rule_new'):.0f}->{f('rule_new_after'):.0f}",
        )
if w in ("r24", "r25"):
    for size in ("0.5", "1.5"):
        for nk in ("invented", "real"):
            for pn in ("none", "all6", "only3", "varied"):
                for q in ("test", "hard", "viet"):
                    f = lambda mode, key, at: 100 * mean(
                        [
                            r[key]
                            for r in rows
                            if (r["size"], r["names"], r["practice"], r["form"], r["mode"])
                            == (size, nk, pn, q, mode)
                            and r["attr"] in at
                        ]
                    )
                    A3, B2 = ("city", "job", "instrument"), ("pet", "food")
                    if any(r["size"] == size and r["names"] == nk and r["practice"] == pn for r in rows):
                        print(
                            f"{size} {nk:8s} practice {pn:5s} {q:4s} | told: city/job/instr {f('told_before','kept',A3):5.1f} pet/food {f('told_before','kept',B2):5.1f} | joint: {f('joint_before','kept',A3):5.1f} {f('joint_before','kept',B2):5.1f} | after deletion told kept {f('told_after','kept',A3+B2):5.1f} deleted {f('told_after','deleted',A3+B2):4.1f} auc {f('told_after','auc',A3+B2):4.1f} | guild deleted {f('told_after','deleted',('guild',)):.0f}"
                        )

if w == "r25":
    for size in ("0.5", "1.5"):
        for ph in ("before", "after"):
            R = [r for r in rows if r["size"] == size and r["n"] == 2000 and r["mode"] == "told_" + ph]
            R and print(
                size,
                "2000 people",
                ph,
                f"rows {len(R)} kept {100*mean([r['kept'] for r in R]):.1f} deleted {100*mean([r['deleted'] for r in R]):.1f} auc {100*mean([r['auc'] for r in R]):.1f}",
            )
if w in ("r26", "r27"):
    LK = [r for r in rows if "lookup" in r]
    rows = [r for r in rows if "lookup" not in r]
    [
        print("look-up", k, "%.1f" % (100 * mean([r["right"] for r in LK if r["lookup"] == k])))
        for k in dict.fromkeys(r["lookup"] for r in LK)
    ]
    for k in sorted({(r["size"], r["kind"], r["form"], r["names"]) for r in rows}):
        g = lambda ph, q: 100 * mean(
            [r[q] for r in rows if (r["size"], r["kind"], r["form"], r["names"]) == k and r["st"] == ph]
        )
        print(
            *k,
            f"n={sum((r['size'], r['kind'], r['form'], r['names']) == k for r in rows)//2} | recall {g('before','kept'):.1f} | after deletion kept {g('after','kept'):.1f} deleted {g('after','deleted'):.2f} | confidence auc known/stranger {g('after','auc_known'):.1f} deleted/stranger {g('after','auc_deleted'):.1f} | with 5% rule: right {g('after','right_said'):.1f} wrong {g('after','wrong_said'):.1f} deleted answered {g('after','deleted_said'):.1f}",
        )
if w == "r28":
    for k in sorted({(r["size"], r["practice"], r["form"], r["st"]) for r in rows}, reverse=True):
        R = [r for r in rows if (r["size"], r["practice"], r["form"], r["st"]) == k]
        c = dd(list)
        [c[a].append(b) for r in R for a, b in zip(r["k"], r["rule"])]
        print(
            *k,
            f"n={len(R)} rule for never-mentioned by k:",
            " ".join(f"{a}:{100*mean(c[a]):.0f}" for a in (0, 1, 2, 5, 10, 20)),
            f"| facts kept {100*mean([r['kept'] for r in R]):.1f} deleted {100*mean([r['deleted'] for r in R]):.1f}",
        )
if w == "r29":
    for k in sorted({(r["size"], r["rule"], r["m"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["rule"], r["m"]) == k]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            *k,
            f"n={len(R)} never-mentioned: surviving groups {f('alive'):.1f} [{' '.join('%.0f' % (100*r['alive']) for r in R)}] deleted groups {f('gone'):.1f} | city kept {f('kept'):.1f} deleted {f('deleted'):.1f}",
        )
if w == "r30":
    for k in sorted({(r["size"], r["rule"], r["practice"], r["feat"], r["st"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["rule"], r["practice"], r["feat"], r["st"]) == k]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            *k,
            f"n={len(R)} surviving groups {f('alive'):.1f} [{' '.join('%.0f' % (100*r['alive']) for r in R)}] deleted groups {f('gone'):.1f} | city kept {f('kept'):.1f} deleted {f('deleted'):.1f}",
        )
if w == "r31":
    for k in sorted({(r["size"], r["rule"], r["feat"], r["n"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["rule"], r["feat"], r["n"]) == k]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            *k,
            f"reps={len(R)} surviving groups {f('alive'):.1f} [{' '.join('%.0f' % (100*r['alive']) for r in R)}] deleted groups {f('gone'):.1f} | city kept {f('kept'):.1f} deleted {f('deleted'):.1f}",
        )
if w == "r32":
    for k in sorted({(r["size"], r["attr"], r["n"], r["mem"]) for r in rows}):
        g = lambda ph, q: 100 * mean(
            [r[q] for r in rows if (r["size"], r["attr"], r["n"], r["mem"]) == k and r["st"] == ph]
        )
        print(
            *k,
            f"reps={sum((r['size'], r['attr'], r['n'], r['mem']) == k for r in rows)//2} before: kept {g('before','kept'):.1f} | after deletion: kept {g('after','kept'):.1f} deleted {g('after','deleted'):.1f} never-mentioned {g('after','never'):.1f}",
        )
if w == "r33":
    for r in rows:
        if "lookup" in r:
            print("string look-up", r["size"], r["rep"], r["n"], "%.1f" % (100 * r["contained"]))
    rows = [r for r in rows if "lookup" not in r]
    for k in sorted({(r["size"], r["n"], r["form"], r["key"], r["lf"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["n"], r["form"], r["key"], r["lf"]) == k]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            k[0],
            "titles",
            k[1],
            k[2],
            k[3],
            "last" if k[4] else "3/4",
            f"rows={len(R)} right book {f('found'):.1f} value {f('value'):.1f} | after deletion: book {f('found_after'):.1f} value {f('value_after'):.1f} deleted value {f('deleted_value'):.1f}",
        )
if w == "r34":
    for k in sorted({(r["size"], r["name"], r["form"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["name"], r["form"]) == k]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            *k,
            f"rows={len(R)} practised key {f('key'):.1f} | longest match {f('longest'):.1f} | tf-idf {f('tfidf'):.1f} | key + tf-idf {f('both'):.1f}",
        )
if w == "r35":
    for k in sorted({(r["size"], r["st"], r["m"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["st"], r["m"]) == k]
        print(
            *k,
            f"n={len(R)} never-mentioned by k:",
            " ".join(
                f"{q}:{100*mean([r['never'][q] for r in R]):.0f}" for q in ("0", "1", "2", "5", "10", "15")
            ),
            f"| kept {100*mean([r['kept'] for r in R]):.0f} deleted {100*mean([r['deleted'] for r in R]):.0f}",
        )
if w == "r36":
    for size in ("0.5", "1.5", "3"):
        for k in ("letters", "meaning", "whole", "letters+meaning", "letters+whole"):
            G = lambda **q: [
                r
                for r in rows
                if r["size"] == size and r["kern"] == k and all(r.get(a) == b for a, b in q.items())
            ]
            A = G(task="A")
            if not A:
                continue
            print(
                size,
                f"{k:16s} n={len(A)} A by k",
                " ".join(
                    f"{q}:{100*mean([r['never'][q] for r in A]):.0f}"
                    for q in ("0", "1", "2", "5", "10", "15")
                ),
                "| B",
                " ".join(
                    f"{u}/{f}:{100*mean([r['alive'] for r in G(task='B', rule=u, form=f)]):.0f}"
                    for u in ("family", "initial", "ending")
                    for f in ("new", "messy", "viet")
                ),
                f"gone max {100*max(r['gone'] for r in G(task='B')):.0f} | C",
                " ".join(
                    f"{f}:{100*mean([r['kept'] for r in G(task='C', form=f)]):.0f}(del {100*mean([r['deleted'] for r in G(task='C', form=f)]):.0f})"
                    for f in ("new", "messy", "viet")
                ),
            )
if w == "r37":
    from collections import Counter

    for size in ("0.5", "1.5"):
        for t in ("A", "B family", "B initial", "B ending", "C"):
            R = [r for r in rows if r["size"] == size and r["task"] == t]
            if not R:
                continue
            bc = max(R[0]["all"], key=lambda c: mean([mean(r["all"][c][:3]) for r in R]))
            f = lambda q: (
                " ".join(
                    f"{k}:{100*mean([r[q][k] for r in R]):.0f}" for k in ("0", "1", "2", "5", "10", "15")
                )
                if t == "A"
                else " ".join("%.0f" % (100 * mean([r[q][i] for r in R])) for i in range(len(R[0][q])))
            )
            print(
                size,
                t,
                f"n={len(R)} chosen {f('sel')} | stale choice {f('stale')} | best in hindsight {bc} mean {[round(100*mean([r['all'][bc][i] for r in R])) for i in range(len(R[0]['all'][bc]))]}",
                f"chosen mean {100*mean([mean(r['all'][str(tuple(r['new']))][:3]) for r in R]):.0f}",
                "| flips",
                sum(r["old"] != r["new"] for r in R),
                "| choices",
                dict(Counter(str(tuple(r["new"])) for r in R)),
            )
if w in ("r38", "r39"):
    SP = [r for r in rows if "spot" in r]
    rows = [r for r in rows if "spot" not in r]
    for size in ("0.5", "1.5", "3"):
        for k in dict.fromkeys(r["spot"] for r in SP):
            R = [r for r in SP if r["size"] == size and r["spot"] == k]
            R and print(
                "name copied",
                size,
                k,
                f"n={len(R)} exact {100*mean([r['exact'] for r in R]):.1f} contains {100*mean([r['contains'] for r in R]):.1f}",
                R[0]["example"],
            )
        for t in ("A", "B family", "B initial", "B ending", "C"):
            for md in ("given", "found"):
                R = [r for r in rows if r["size"] == size and r["task"] == t and r["mode"] == md]
                if R:
                    print(
                        size,
                        t,
                        md,
                        f"n={len(R)}",
                        (
                            " ".join(
                                f"{k}:{100*mean([r['sel'][k] for r in R]):.0f}"
                                for k in ("0", "1", "2", "5", "10", "15")
                            )
                            if t == "A"
                            else " ".join(
                                "%.0f" % (100 * mean([r["sel"][i] for r in R]))
                                for i in range(len(R[0]["sel"]))
                            )
                        ),
                    )
if w == "r40":
    for size in ("1.5", "3"):
        for t in ("A", "C"):
            for md in ("given", "found", "letters", "retrained"):
                R = [r for r in rows if r["size"] == size and r["task"] == t and r["mode"] == md]
                if R:
                    print(
                        size,
                        t,
                        f"{md:9s} n={len(R)}",
                        (
                            " ".join(
                                f"{k}:{100*mean([r['sel'][k] for r in R]):.0f}"
                                for k in ("0", "1", "2", "5", "10", "15")
                            )
                            if t == "A"
                            else "new messy viet deleted: "
                            + " ".join("%.1f" % (100 * mean([r["sel"][i] for r in R])) for i in range(4))
                        ),
                    )
if w == "r41":
    for size in ("0.5", "1.5"):
        for m in ("recipe", "letters", "meaning", "retrained", "fine-tuned"):
            for k in (2, 5, 10, 50):
                R = [r for r in rows if (r["size"], r["m"], r["k"]) == (size, m, k)]
                R and print(
                    size,
                    f"{m:10s} k={k:<3} n={len(R)} surviving categories {100*mean([r['alive'] for r in R]):.1f} [{' '.join('%.0f' % (100*r['alive']) for r in R)}] deleted categories {100*mean([r['gone'] for r in R]):.1f}",
                    (
                        dict(
                            (str(c), [r.get("choice") for r in R].count(c))
                            for c in [
                                x
                                for i, x in enumerate([r.get("choice") for r in R])
                                if x and x not in [r.get("choice") for r in R][:i]
                            ]
                        )
                        if m == "recipe"
                        else ""
                    ),
                )
if w == "r42":
    for n in ("qwen0.5b", "minilm", "bge"):
        print(n, "weights", [r["weights"] for r in rows if r["size"] == n and "weights" in r])
        W = [r for r in rows if r["size"] == n and r.get("task") == "words"]
        W and print(
            "  words by k",
            " ".join(
                f"{q}:{100*mean([r['sel'][q] for r in W]):.0f}" for q in ("0", "1", "2", "5", "10", "15")
            ),
            "n",
            len(W),
        )
        for mm in ("recipe", "meaning", "letters"):
            print(
                "  news",
                mm,
                " ".join(
                    f"k={k}: {100*mean([r['alive'] for r in rows if r['size'] == n and r.get('m') == mm and r['k'] == k]):.1f}"
                    for k in (2, 5, 10, 50)
                ),
            )
if w in ("r43", "r45"):
    for k in (5, 10, 50):
        T = {
            (lr, n): [r["alive"] for r in rows if (r["k"], r["lr"], r["steps"]) == (k, lr, n)]
            for lr in (1e-5, 2.5e-5, 5e-5, 1e-4, 2e-4, 5e-4)
            for n in (100, 300, 900)
        }
        T = {a: b for a, b in T.items() if b}
        if not T:
            continue
        b = max(T, key=lambda a: mean(T[a]))
        print(
            "k",
            k,
            " ".join(f"{a[0]:g}/{a[1]}:{100*mean(v):.1f}(n{len(v)})" for a, v in T.items()),
            "| best",
            b,
            "%.1f" % (100 * mean(T[b])),
            "[%s]" % " ".join("%.0f" % (100 * x) for x in T[b]),
        )
if w == "r44":
    for k in sorted({(r["lr"], r["steps"]) for r in rows}):
        R = [r for r in rows if (r["lr"], r["steps"]) == k]
        print(
            k,
            f"n={len(R)}",
            " ".join(
                f"{q}:{100*mean([r['sel'][q] for r in R]):.0f}" for q in ("0", "1", "2", "5", "10", "15")
            ),
        )
if w in ("r46", "r46b"):
    rows += [
        json.loads(l)
        for f in glob.glob("results/*/*/cu-lml-r46*/*.jsonl")
        for l in open(f)
        if w == "r46b" and "r46b" not in f and "error" not in l and "adapter" not in l
    ]
    for n in ("qwen0.5b", "minilm", "bge"):
        for mm in ("recipe", "meaning", "letters"):
            print(
                n,
                mm,
                " ".join(
                    f"k={k}: {100*mean([r['alive'] for r in rows if r['size'] == n and r.get('m') == mm and r['k'] == k]):.1f} (n{sum(1 for r in rows if r['size'] == n and r.get('m') == mm and r['k'] == k)})"
                    for k in (2, 5, 10, 50)
                ),
                "| deleted max %.1f"
                % (
                    100
                    * max([r["gone"] for r in rows if r["size"] == n and r.get("m") == mm] or [float("nan")])
                ),
            )
    for lr in (5e-5, 1e-4, 2e-4):
        print(
            "adapter",
            lr,
            " ".join(
                f"k={k}: {100*mean([r['alive'] for r in rows if r.get('m') == 'adapter' and r['lr'] == lr and r['k'] == k]):.1f} (n{sum(1 for r in rows if r.get('m') == 'adapter' and r['lr'] == lr and r['k'] == k)})"
                for k in (5, 10, 50)
            ),
        )
if w == "r47":
    for k in [k for k in rows[0] if k != "rep"]:
        print(
            f"{k:28s} {100*mean([r[k] for r in rows]):.1f}  [{' '.join('%.0f' % (100*r[k]) for r in rows)}]"
        )
if w in ("r48", "r49"):
    for k in sorted({(r["size"], r["pool"], r["lf"]) for r in rows}):
        R = [r for r in rows if (r["size"], r["pool"], r["lf"]) == k]
        f = lambda q: 100 * mean([r[q] for r in R])
        print(
            k[0],
            f"{k[1]:15s} layer {R[0]['layer']:2d} n={len(R)} reviews {f('reviews'):.1f} | short: plain {f('plain'):.0f} negated {f('negated'):.0f} contrast {f('contrast'):.0f} reported {f('reported'):.0f} | in paragraph: plain {f('plain_long'):.0f} negated {f('negated_long'):.0f} contrast {f('contrast_long'):.0f} reported {f('reported_long'):.0f} | said positive on negated {f('negated_saidpos'):.0f} / {f('negated_long_saidpos'):.0f}",
        )
