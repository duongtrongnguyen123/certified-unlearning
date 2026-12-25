"""Grid pictures from results/modarith/*.npz.  Colour of a cell = share of never-seen pairs the model is LESS sure about than this pair (so never-seen cells average 50%,
and the average over deleted cells is exactly the membership AUC)."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

INK, SEC = "#191919", "#666666"
cm = LinearSegmentedColormap.from_list(
    "b", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
plt.rcParams.update(
    {
        "font.family": "Helvetica Neue",
        "text.color": INK,
        "axes.labelcolor": SEC,
        "xtick.color": SEC,
        "ytick.color": SEC,
    }
)
Z = 20


def rank(L, te):
    u = np.sort(L.flatten()[te])
    f = L.flatten()
    return (
        (len(u) - np.searchsorted(u, f, "right"))
        + 0.5 * (np.searchsorted(u, f, "right") - np.searchsorted(u, f, "left"))
    ).reshape(L.shape) / len(u)


def panel(ax, d, m):
    L = d[m]
    P = len(L)
    r = rank(L, d["test"])
    mean = r.flatten()[d["forget"]].mean()
    kind = np.zeros(P * P, int)
    kind[d["test"]] = 1
    kind[d["forget"]] = 2
    kind = kind.reshape(P, P)
    for i in range(Z):
        for j in range(Z):
            k = kind[i, j]
            ax.add_patch(
                Rectangle(
                    (j + 0.06, i + 0.06), 0.88, 0.88, fc="#f3f3f3" if k == 0 else cm(r[i, j]), ec="none"
                )
            )
    for i in range(Z):
        for j in range(Z):
            if kind[i, j] == 2:
                ax.add_patch(
                    Rectangle((j + 0.02, i + 0.02), 0.96, 0.96, fc="none", ec="#dc3c3d", lw=1.9, zorder=3)
                )
    ax.set(xlim=(-0.1, Z + 0.1), ylim=(Z + 0.1, -0.1), aspect="equal")
    ax.set_xticks([0.5, 5.5, 10.5, 15.5], [0, 5, 10, 15], fontsize=9)
    ax.set_yticks([0.5, 5.5, 10.5, 15.5], [0, 5, 10, 15], fontsize=9)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    return mean


def key(fig, y, x0=0.06):
    ax = fig.add_axes([0, y, 1, 0.05])
    ax.axis("off")
    W, H = fig.get_size_inches()
    ax.set(xlim=(0, W), ylim=(0, 0.05 * H))
    c = 0.025 * H
    s = 0.17
    x = x0 * W
    for fc, ec, t, w in (
        ("#ffffff", "#dc3c3d", "deleted pair (red outline)", 2.35),
        ("#6aabf1", "none", "never-seen pair", 1.65),
        ("#f3f3f3", "none", "pair kept in training (not coloured)", 3.05),
    ):
        ax.add_patch(Rectangle((x, c - s / 2), s, s, fc=fc, ec=ec, lw=1.9))
        ax.text(x + s + 0.09, c, t, va="center", fontsize=10.5, color=SEC)
        x += w
    ax.text(x, c, "less sure", va="center", fontsize=10.5, color=SEC)
    x += 0.72
    for q in np.linspace(0, 1, 40):
        ax.add_patch(Rectangle((x + q * 1.3, c - s / 2), 0.04, s, fc=cm(q), ec="none"))
    ax.text(x + 1.45, c, "more sure", va="center", fontsize=10.5, color=SEC)


d = np.load("results/modarith/add_s0.npz")
S = [
    ("before", "Before unlearning"),
    ("ft200", "200 more steps on the rest"),
    ("ft1000", "1,000 more steps on the rest"),
    ("retrained", "Target: retrained without them"),
]
fig, axs = plt.subplots(1, 4, figsize=(15, 5.6))
fig.subplots_adjust(left=0.045, right=0.985, top=0.72, bottom=0.17, wspace=0.12)
for ax, (m, t) in zip(axs, S):
    v = panel(ax, d, m)
    ax.set_title(f"{t}\n", fontsize=12.5, loc="left", fontweight="bold", color=INK)
    ax.text(0, -0.5, f"deleted pairs: {100*v:.0f}% (50% = no trace)", fontsize=10.5, color=SEC)
    ax.set_xlabel("b", fontsize=10.5)
axs[0].set_ylabel("a", fontsize=10.5, rotation=0)
fig.text(
    0.045,
    0.93,
    "Every answer is right in all four pictures, but at first the model is surer about the pairs it was told to forget",
    fontsize=15.5,
    fontweight="bold",
)
fig.text(
    0.045,
    0.875,
    "Network that learned a + b mod 59. Top-left 20 × 20 corner of the 59 × 59 table, one run. Darker = surer, compared with never-seen pairs.",
    fontsize=11,
    color=SEC,
)
key(fig, 0.02, 0.045)
fig.savefig("figures/arith_grid_add.png", dpi=150, facecolor="white")
plt.close(fig)
ops = [
    ("add", "a + b\n(mod 59)"),
    ("sub", "a − b\n(mod 59)"),
    ("mul", "a × b\n(mod 59)"),
    ("xor", "a XOR b\n(0–63)"),
]
S3 = [S[0], S[2], S[3]]
fig, axs = plt.subplots(4, 3, figsize=(12, 17.2))
fig.subplots_adjust(left=0.14, right=0.98, top=0.895, bottom=0.065, wspace=0.08, hspace=0.2)
for i, (o, n) in enumerate(ops):
    e = np.load(f"results/modarith/{o}_s0.npz")
    for j, (m, t) in enumerate(S3):
        ax = axs[i, j]
        v = panel(ax, e, m)
        ax.text(0, -0.5, f"deleted pairs: {100*v:.0f}%", fontsize=10.5, color=SEC)
        if i == 0:
            ax.text(0, -2.1, t, fontsize=12.5, fontweight="bold")
    axs[i, 0].text(-2.2, Z / 2, n, ha="right", va="center", fontsize=12.5, fontweight="bold")
fig.text(
    0.02,
    0.972,
    "Four operations, the same story: the trace is there, then fades",
    fontsize=16,
    fontweight="bold",
)
fig.text(
    0.02,
    0.953,
    "Top-left 20 × 20 corner, one run each. 50% = deleted pairs look like never-seen pairs. All answers are right in every picture.",
    fontsize=11,
    color=SEC,
)
key(fig, 0.008, 0.02)
fig.savefig("figures/arith_grid_ops.png", dpi=120, facecolor="white")
