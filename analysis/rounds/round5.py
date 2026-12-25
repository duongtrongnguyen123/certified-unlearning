"""Round-5 tables: provable convex certificate (job_cert), retain-trained start (r_*), plain Gaussian init (gi)."""

import json, glob, collections, os
import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")


def load(*slugs):
    rows = []
    for s in slugs:
        for f in glob.glob(f"{R}/*/*/{s}/results_*.jsonl"):
            rows += [json.loads(l) for l in open(f)]
    return rows


def cert():
    rows = load("cu-cert-mnist", "cu-cert-tl")
    print("errors", sum(r.get("kind") == "error" for r in rows))
    rows = [r for r in rows if r.get("kind") == "cert"]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["ds"], r["lr"], r["wd"], r["k"])].append(r)
    print(
        "| ds | lr | wd | k | acc | retrain 1ep | ||x|| | true Δ/||x|| | bound Δ/||x|| | slack | "
        "bound: ε=0.1 | ε=1 | ε=10 (noise only → +1 ep) | measured: ε=1 | ε=10 |"
    )
    for key in sorted(g):
        x = g[key]
        m = lambda f: np.mean([f(r) for r in x])

        def cell(which, eps):
            a = [q for r in x for q in r["runs"] if q["which"] == which and q["eps"] == eps]
            return (
                f"{np.mean([q['test_noise'] for q in a]):.3f}→{np.mean([q['test_ft1'] for q in a]):.3f}"
                if a
                else "-"
            )

        print(
            f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {m(lambda r: r['acc_D']):.3f} | {m(lambda r: r['retrain_1ep']):.3f} | "
            f"{m(lambda r: r['norm']):.2f} | {m(lambda r: r['delta_true'] / r['norm']):.5f} | {m(lambda r: r['delta_bound'] / r['norm']):.5f} | "
            f"{m(lambda r: r['delta_bound'] / max(r['delta_true'], 1e-12)):.1f} | {cell('bound', 0.1)} | {cell('bound', 1.0)} | "
            f"{cell('bound', 10.0)} | {cell('measured', 1.0)} | {cell('measured', 10.0)} |"
        )


def budget():
    new = [r for r in load("cu-rstart-cifar", "cu-rstart-mnist") if r.get("kind") == "budget"]
    old = [
        r
        for r in load("cu-cifar-s012", "cu-wave4-lr", "cu-mnist", "cu-lr-mnist")
        if r.get("kind") == "budget"
    ]
    for ds in ("cifar10", "mnist"):
        Bs = sorted({r["B"] for r in new if r["ds"] == ds})
        print(f"\n{ds}: test acc | " + " | ".join(f"B={b}" for b in Bs))
        seen = set()
        for src, tag in ((new, ""), (old, " (earlier run)")):
            for mth in sorted({r["method"] for r in src if r["ds"] == ds}):
                if mth in seen or (
                    src is old and mth.split("@")[0] not in ("gc", "c_gc", "mc", "c_mc", "op", "c_op", "rt")
                ):
                    continue
                seen.add(mth)
                cells = []
                for b in Bs:
                    x = [r for r in src if r["ds"] == ds and r["method"] == mth and r["B"] == b]
                    cells.append(
                        f"{np.mean([r['test'] for r in x]):.3f}±{np.std([r['test'] for r in x]):.3f} "
                        f"(pu {np.mean([r['post_unlearn_val'] for r in x]):.2f})"
                        if x
                        else "-"
                    )
                print(f"| {mth}{tag} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    cert()
    budget()
