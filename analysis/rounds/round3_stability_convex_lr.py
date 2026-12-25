"""Round-3 tables: stability dynamics, convex control, LR sweeps on MNIST/transfer, wide-net seeds."""

import json, glob, collections, os, sys
import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results")


def load(*slugs):
    rows = []
    for s in slugs:
        for f in glob.glob(f"{R}/*/*/{s}/results_*.jsonl"):
            rows += [json.loads(l) for l in open(f)]
    return [r for r in rows if r.get("kind") not in ("error",)], [r for r in rows if r.get("kind") == "error"]


def ms(x):
    x = np.array(x, float)
    return f"{x.mean():.3f}±{x.std():.3f}" if len(x) else "-"


def stab(slugs, title):
    rows, err = load(*slugs)
    rows = [r for r in rows if r["kind"] == "stab"]
    if not rows:
        return
    print(f"\n## {title}  (errors {len(err)})")
    print(
        "| ds | removed | recipe (ep, lr, wd) | n | acc | Delta/||x|| | test disagreement | oracle eps=1 val B=0 / test B=1 | oracle eps=10 val B=0 / test B=1 |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["ds"], r["k"], r["ep"], r["lr"], r["wd"])].append(r)
    for key in sorted(g):
        x = g[key]

        def orc(eps):
            a = [o["val_after_noise"] for r in x for o in r["oracle"] if o["eps"] == eps and o["B"] == 0]
            b = [o["test"] for r in x for o in r["oracle"] if o["eps"] == eps and o["B"] == 1]
            return f"{np.mean(a):.3f} / {np.mean(b):.3f}" if a else "-"

        print(
            f"| {key[0]} | {key[1]} | {key[2]}, {key[3]}, {key[4]} | {len(x)} | {ms([r['acc_D'] for r in x])} | "
            f"{ms([r['delta'] / r['norm_D'] for r in x])} | {ms([r.get('disagree', float('nan')) for r in x])} | {orc(1.0)} | {orc(10.0)} |"
        )
    # trajectories for the default recipe
    print("\nDelta/||x|| over training (default recipe, mean over seeds):")
    for key in sorted(g):
        x = [r for r in g[key] if r.get("traj")]
        if not x:
            continue
        n = min(len(r["traj"]) for r in x)
        t = np.mean([[a / max(b, 1e-9) for a, b in r["traj"][:n]] for r in x], 0)
        idx = sorted(set([0, 1, 2, 4, 9, n // 4, n // 2, 3 * n // 4, n - 1]) & set(range(n)))
        print(f"  {key}: " + ", ".join(f"ep{i + 1}={t[i]:.4f}" for i in idx))


def budget(slugs, title, extra=()):
    rows, err = load(*slugs)
    rows = [r for r in rows if r["kind"] == "budget"]
    if not rows:
        return
    print(f"\n## {title}  (errors {len(err)})")
    for ds in sorted({r["ds"] for r in rows}):
        Bs = sorted({r["B"] for r in rows if r["ds"] == ds})
        ms_ = sorted({r["method"] for r in rows if r["ds"] == ds})
        print(f"\n{ds}: test acc (n seeds) " + "".join(f"| B={b} " for b in Bs))
        for m in ms_:
            cells = []
            for b in Bs:
                x = [r for r in rows if r["ds"] == ds and r["method"] == m and r["B"] == b]
                cells.append(
                    f"{ms([r['test'] for r in x])} ({len(x)})"
                    + "".join(f" {k}={np.mean([r[k] for r in x]):.3f}" for k in extra)
                )
            print(f"| {m} | " + " | ".join(cells) + " |")
    bases = [r for r in load(*slugs)[0] if r["kind"] == "base"]
    for ds in sorted({r["ds"] for r in bases}):
        for w in ("full", "retain"):
            x = [r for r in bases if r["ds"] == ds and r["which"] == w]
            print(
                f"base {ds} {w}: test {ms([r['test'] for r in x])} forget {ms([r['forget'] for r in x])} mia {ms([r['mia'] for r in x])} norm {np.mean([r['norm'] for r in x]):.2f}"
            )


def sweep(slugs, title):
    rows, err = load(*slugs)
    rows = [r for r in rows if r["kind"] == "budget" and "gcn" in r["method"]]
    if not rows:
        return
    print(f"\n## {title}")
    for ds in sorted({r["ds"] for r in rows}):
        print(
            f"\n{ds} B=1: | sigma/k | rho | post-unlearn val trained/ctrl | cos | final test trained/ctrl |"
        )
        ks = sorted({r["noise_div"] for r in rows if r["ds"] == ds})
        for k in ks:
            t = [
                r for r in rows if r["ds"] == ds and r["noise_div"] == k and not r["method"].startswith("c_")
            ]
            c = [r for r in rows if r["ds"] == ds and r["noise_div"] == k and r["method"].startswith("c_")]
            f = lambda x, key: np.mean([r[key] for r in x]) if x else float("nan")
            print(
                f"| {k:g} | {f(t, 'rho'):.3g} | {f(t, 'post_unlearn_val'):.3f}/{f(c, 'post_unlearn_val'):.3f} | {f(t, 'cos_to_orig'):+.3f} | {f(t, 'test'):.3f}/{f(c, 'test'):.3f} |"
            )


if __name__ == "__main__":
    stab(["cu-stab2-mnist", "cu-stab2-cifar"], "Stability dynamics (stab2)")
    stab(["cu-convex"], "Convex control: stability")
    sweep(["cu-convex"], "Convex control: noise sweep, trained vs untrained start")
    budget(["cu-convex"], "Convex control: budget rows", extra=("post_unlearn_val",))
    budget(["cu-lr-mnist"], "LR sweep MNIST")
    budget(["cu-lr-tl"], "LR sweep transfer")
    budget(["cu-wide", "cu-wide-s2", "cu-wide-s4"], "Wide net, all seeds", extra=("mia",))
