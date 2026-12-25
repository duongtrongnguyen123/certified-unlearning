import json, glob, collections, statistics as st, math

R = [json.loads(l) for f in glob.glob("results/*/*/cu-ar2-main-*/ar2_*.jsonl") for l in open(f)]
E = [r for r in R if r["kind"] == "error"]
print("rows", len(R), "errors", len(E), *[(r["job"], r["err"][-200:]) for r in E])
m = lambda v: st.mean(v) if v else float("nan")
g = collections.defaultdict(list)
for r in R:
    if r["kind"] == "A":
        g[(r["task"], r["arm"])].append(r)
ARM = ["D", "ft0.02", "ft0.05", "ft0.1", "ft0.25", "ft0.5", "wrong0.05", "R"]
for t in ("s5", "s5big", "cond", "abc", "rand", "poly", "rsym"):
    if (t, "D") not in g:
        continue
    d = g[(t, "D")]
    print(
        f"\nA {t}: params {d[0]['params']} seeds {len(d)} forgotten {d[0]['nf']} | steps D {[r['steps'] for r in d]} R {[r['steps'] for r in g[(t,'R')]]} ok {[r['ok'] for r in d+g[(t,'R')]]}"
    )
    for a in ARM:
        v = g[(t, a)]
        print(
            f"  {a:9s} AUC {100*m([r['auc'] for r in v]):5.1f} [{100*min(r['auc'] for r in v):.1f},{100*max(r['auc'] for r in v):.1f}] acc forgotten {100*m([r['fg'] for r in v]):5.1f} never taught {100*m([r['te'] for r in v]):5.1f}"
            + (
                f" | kept {100*m([r['fg_kept'] for r in v]):5.1f} gone {100*m([r['fg_gone'] for r in v]):5.1f} | unseen: mirror taught {100*m([r['te_mirror_taught'] for r in v]):5.1f} not {100*m([r['te_mirror_not'] for r in v]):5.1f}  per seed gone {[round(100*r['fg_gone']) for r in v]}"
                if "fg_kept" in d[0]
                else ""
            )
        )
for t in ("s5", "s5big"):
    c = [r for r in R if r["kind"] == "C" and r["task"] == t]
    if not c:
        continue
    print("\nC", t, "start AUC", [round(100 * r["auc"], 1) for r in c if r["t"] == 0])
    K = sorted({(r["lr"], r["wd"]) for r in c if r["t"]})
    U = (0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0)
    print("  AUC at u=lr*wd*t:")
    print("  lr,wd      " + " ".join("%6g" % u for u in U))
    for k in K:
        print(
            "  %-11s" % str(k),
            " ".join(
                "%6.1f"
                % (
                    100
                    * m(
                        [r["auc"] for r in c if (r["lr"], r["wd"]) == k and abs(r["u"] - u) < 0.03 * u + 1e-3]
                    )
                )
                for u in U
            ),
        )
    print("  AUC at equal t:", " ".join("%6d" % t_ for t_ in (50, 100, 200, 400, 1000)))
    for k in K:
        print(
            "  %-11s" % str(k),
            " ".join(
                "%6.1f" % (100 * m([r["auc"] for r in c if (r["lr"], r["wd"]) == k and r["t"] == t_]))
                for t_ in (50, 100, 200, 400, 1000)
            ),
        )
for t in ("s5", "rand"):
    d = [r for r in R if r["kind"] == "D" and r["task"] == t]
    if not d:
        continue
    print("\nD", t, "D itself row", [round(100 * r["row"], 1) for r in d if r["arm"] == "D"])
    for a in ("R", "ft0.1", "wrong0.05"):
        print(
            f"  {a:9s}",
            " ".join(
                "k=%d: %5.1f (%4.1f)"
                % (
                    k,
                    100 * m([r["row"] for r in d if r["arm"] == a and r["k"] == k]),
                    100 * m([r["other"] for r in d if r["arm"] == a and r["k"] == k]),
                )
                for k in (0, 1, 2, 3, 5, 10, 20, 40)
            ),
        )
