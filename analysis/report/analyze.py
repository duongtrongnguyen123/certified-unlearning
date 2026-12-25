"""Aggregate results/*.jsonl from the Kaggle shards -> tables (stdout + results/summary.md) and plots."""

import json, glob, sys, os, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = []
for f in glob.glob(f"{ROOT}/results/*/*/*/results_*.jsonl") + glob.glob(f"{ROOT}/results/results_*.jsonl"):
    if "/_" in f:
        continue
    R += [json.loads(l) for l in open(f) if l.strip()]
err = [r for r in R if r["kind"] == "error"]
out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
P(f"# rows={len(R)} errors={len(err)}")
for e in err[:3]:
    P("ERROR", e["job"], e["err"][-300:])

NAMES = {
    "rt": "retrain",
    "gc": "GradClip (paper sigma)",
    "gc_t": "GradClip (true eps=1 sigma)",
    "mc": "ModelClip",
    "op": "OutputPert",
    "ft": "finetune, no unlearning",
    "c_gc": "CTRL GradClip from UNTRAINED",
    "c_mc": "CTRL ModelClip from UNTRAINED",
    "c_op": "CTRL OutputPert from UNTRAINED",
}


class _N(dict):
    def __missing__(self, k):
        if "@" in k:
            m, lr = k.split("@")
            return f"{dict.get(self, m, m)} [ft lr {lr}]"
        return k


NAMES = _N(NAMES)
ORDER = list(dict.keys(NAMES))

# ---------------- base models
P("\n## Base models")
P("| ds | seed | which | val | test | forget | MIA | norm | params |")
P("|---|---|---|---|---|---|---|---|---|")
for r in sorted([r for r in R if r["kind"] == "base"], key=lambda r: (r["ds"], r["seed"], r["which"])):
    P(
        f"| {r['ds']} | {r['seed']} | {r['which']} | {r['val']:.3f} | {r['test']:.3f} | {r['forget']:.3f} | {r['mia']:.3f} | {r['norm']:.1f} | {r['nparams']} |"
    )

# ---------------- budget curves
B = [r for r in R if r["kind"] == "budget"]
agg = collections.defaultdict(list)
for r in B:
    agg[(r["ds"], r["method"], r["B"])].append(r)
for ds in sorted({r["ds"] for r in B}):
    present = sorted({k[1] for k in agg if k[0] == ds})
    meths = [m for m in ORDER if m in present] + [m for m in present if m not in ORDER]
    buds = sorted({k[2] for k in agg if k[0] == ds})
    P(f"\n## {ds}: test accuracy vs compute budget (mean ± sd over seeds; n)")
    P("| method | " + " | ".join(f"B={b}" for b in buds) + " |")
    P("|---|" + "---|" * len(buds))
    for m in meths:
        cells = []
        for b in buds:
            v = [x["test"] for x in agg[(ds, m, b)]]
            cells.append(f"{np.mean(v):.3f}±{np.std(v):.3f}" if v else "-")
        P(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    P(f"\n### {ds}: val acc right after the unlearning step (before fine-tune) / cos(x_T, x_hat) / ||x_T||")
    P("| method | " + " | ".join(f"B={b}" for b in buds) + " |")
    P("|---|" + "---|" * len(buds))
    for m in meths:
        cells = []
        for b in buds:
            v = agg[(ds, m, b)]
            cells.append(
                f"{np.mean([x['post_unlearn_val'] for x in v]):.2f} / {np.mean([x['cos_to_orig'] for x in v]):+.3f} / {np.mean([x['post_unlearn_norm'] for x in v]):.1f}"
                if v
                else "-"
            )
        P(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
    P(f"\n### {ds}: loss-threshold MIA AUC on forget set vs test (0.5 = forget set looks unseen)")
    P("| method | " + " | ".join(f"B={b}" for b in buds) + " |")
    P("|---|" + "---|" * len(buds))
    for m in meths:
        P(
            f"| {NAMES[m]} | "
            + " | ".join(
                f"{np.mean([x['mia'] for x in agg[(ds, m, b)]]):.3f}" if agg[(ds, m, b)] else "-"
                for b in buds
            )
            + " |"
        )
    # paper-style: epochs to reach target (on mean test-acc curve, linear in available budgets)
    best = max(np.mean([x["test"] for x in agg[(ds, "rt", b)]]) for b in buds if agg[(ds, "rt", b)])
    targets = [round(best * f, 3) for f in (0.6, 0.7, 0.8, 0.9, 0.95)]
    P(
        f"\n### {ds}: smallest budget whose mean test acc >= target (paper Table 2 style); retrain best={best:.3f}"
    )
    P("| target | " + " | ".join(NAMES[m] for m in meths) + " |")
    P("|---|" + "---|" * len(meths))
    for t in targets:
        row = []
        for m in meths:
            ok = [b for b in buds if agg[(ds, m, b)] and np.mean([x["test"] for x in agg[(ds, m, b)]]) >= t]
            row.append(str(min(ok)) if ok else ">" + str(max(buds)))
        P(f"| {t:.3f} | " + " | ".join(row) + " |")
    # paired difference trained-start vs untrained-start control
    P(
        f"\n### {ds}: does starting from the TRAINED model matter? test acc (trained) - (untrained control), mean over seeds"
    )
    for m in ("gc", "mc", "op"):
        if (ds, "c_" + m, buds[0]) not in agg:
            continue
        diffs = []
        for b in buds:
            a = {x["seed"]: x["test"] for x in agg[(ds, m, b)]}
            c = {x["seed"]: x["test"] for x in agg[(ds, "c_" + m, b)]}
            d = [a[s] - c[s] for s in a if s in c]
            diffs.append(f"B={b}: {np.mean(d):+.3f}" if d else f"B={b}: -")
        P(f"- {NAMES[m]}: " + ", ".join(diffs))

# ---------------- audit
A = [r for r in R if r["kind"] == "audit"]
if A:
    P("\n## Empirical privacy audit of U (A(D) vs A(D\\Df) starts; R runs per side; 95% Clopper-Pearson)")
    P(
        "| ds | cfg | T | sigma | ||x̂_D - x̂_R|| | clipped start dist | coupled shift after U | eps_lb proj | eps_lb forget-loss | eps_lb forget-acc | forget-loss mean D / R |"
    )
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(A, key=lambda r: (r["ds"], r["cfg"])):
        ml = r["mean_floss"]
        P(
            f"| {r['ds']} | {r['cfg']} | {r.get('cfg_T')} | {r.get('cfg_sigma'):.4g} | {r['start_dist']:.2f} | {r['clipped_start_dist']:.3g} | "
            f"{r['coupled_shift_mean']:.3g} | {r['eps_lb_proj']:.2f} | {r['eps_lb_floss']:.2f} | {r['eps_lb_facc']:.2f} | {ml[0]:.3f} / {ml[1]:.3f} |"
        )

# ---------------- C0 sweep
C = [r for r in R if r["kind"] == "c0sweep"]
if C:
    P(
        "\n## C0 sweep (GradClip, lam=50, C1=10, gamma=0.01, paper-code sigma): trained start vs untrained control"
    )
    P("| C0 | T | sigma | B | post-unlearn val (trained/ctrl) | cos(x_T,x̂) | final test (trained/ctrl) |")
    P("|---|---|---|---|---|---|---|")
    g = collections.defaultdict(dict)
    for r in C:
        g[(r["C0"], r["B"])][r["ctrl"]] = r
    for (c0, b), d in sorted(g.items()):
        t, c = d.get(False), d.get(True)
        if t and c:
            P(
                f"| {c0} | {t['T']} | {t['sigma']:.3f} | {b} | {t['post_unlearn_val']:.3f} / {c['post_unlearn_val']:.3f} | {t['cos_to_orig']:+.3f} | {t['test']:.3f} / {c['test']:.3f} |"
            )

txt = "\n".join(out)
print(txt)
open(f"{ROOT}/results/summary.md", "w").write(txt + "\n")

# ---------------- plots
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dss = sorted({r["ds"] for r in B})
    fig, axs = plt.subplots(1, len(dss), figsize=(5.2 * len(dss), 4), squeeze=False)
    sty = {
        "rt": ("k", "-"),
        "gc": ("C0", "-"),
        "gc_t": ("C0", ":"),
        "mc": ("C1", "-"),
        "op": ("C2", "-"),
        "ft": ("0.6", "--"),
        "c_gc": ("C0", "--"),
        "c_mc": ("C1", "--"),
        "c_op": ("C2", "--"),
    }
    for ax, ds in zip(axs[0], dss):
        buds = sorted({k[2] for k in agg if k[0] == ds})
        for m, (c, ls) in sty.items():
            pts = [
                (
                    b,
                    np.mean([x["test"] for x in agg[(ds, m, b)]]),
                    np.std([x["test"] for x in agg[(ds, m, b)]]),
                )
                for b in buds
                if agg[(ds, m, b)]
            ]
            if pts:
                b_, mu, sd = map(np.array, zip(*pts))
                ax.errorbar(b_, mu, sd, color=c, ls=ls, marker="o", ms=3, lw=1.3, capsize=2, label=NAMES[m])
        ax.set_title(ds)
        ax.set_xlabel("compute budget (epochs)")
        ax.set_ylabel("test accuracy")
        ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{ROOT}/results/budget_curves.png", dpi=140)
    print("saved results/budget_curves.png")
except Exception as e:
    print("plot failed", e)
