"""Deleted pairs sorted into five equal confidence groups defined by the held-out pairs (so held-out pairs are 20% in each).  Three runs pooled, ranks taken within each run."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SEC, RED = "#191919", "#666666", "#dc3c3d"
plt.rcParams.update(
    {"font.family": "Helvetica Neue", "text.color": INK, "xtick.color": SEC, "ytick.color": SEC}
)


def ranks(m, s):
    d = np.load(f"results/modarith/add_s{s}.npz")
    L = d[m].flatten()
    u = np.sort(L[d["test"]])
    f = L[d["forget"]]
    hi, lo = np.searchsorted(u, f, "right"), np.searchsorted(u, f, "left")
    return ((len(u) - hi) + 0.5 * (hi - lo)) / len(u)


fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.6), sharey=True)
fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.16, wspace=0.08, hspace=0.5)
for k, (ax, (m, t)) in enumerate(
    zip(
        axs.flat,
        (
            ("before", "Trước khi quên"),
            ("ft200", "Học tiếp 200 bước"),
            ("ft1000", "Học tiếp 1.000 bước"),
            ("retrained", "Huấn luyện lại (đích)"),
        ),
    )
):
    R = [ranks(m, s) for s in range(3)]
    h = np.mean([np.histogram(r, bins=np.linspace(0, 1, 6))[0] / len(r) for r in R], 0) * 100
    auc = np.mean([r.mean() for r in R]) * 100
    print(t, h.round(1), "AUC %.1f" % auc)
    ax.bar(range(5), h, width=0.8, color="#2370cd", zorder=2)
    ax.axhline(20, color=RED, lw=1.8, ls=(0, (4, 2)), zorder=3)
    for i, v in enumerate(h):
        ax.text(
            i,
            max(v, 20 if v > 8 else 0) + 2.5,
            ">99%" if 99 < v < 100 else f"{v:.0f}%",
            ha="center",
            fontsize=10,
            color=INK,
            zorder=4,
        )
    ax.set_title(t, loc="left", fontsize=12, fontweight="bold", color=INK, pad=8)
    ax.text(1, 1.035, f"AUC {auc:.0f}%", transform=ax.transAxes, ha="right", fontsize=10.5, color=SEC)
    ax.set_xticks(range(5), ["kém chắc\nnhất", "", "", "", "chắc chắn\nnhất"], fontsize=10)
    ax.set_ylim(0, 113)
    ax.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=10)
    ax.tick_params(length=0)
    ax.grid(axis="y", color="#ececec", zorder=0)
    ax.set_axisbelow(True)
    [ax.spines[x].set_visible(False) for x in ("top", "right", "left")]
    ax.spines["bottom"].set_color("#cccccc")
fig.text(0.085, 0.025, "Cột xanh: tỉ lệ cặp đã xoá rơi vào từng nhóm", fontsize=10.5, color=SEC)
fig.text(0.62, 0.025, "- - -", color=RED, fontsize=11, fontweight="bold")
fig.text(0.675, 0.025, "cặp kiểm tra: 20% mỗi nhóm", fontsize=10.5, color=SEC)
fig.savefig("report/images/arith_hist_vi.png", dpi=200, facecolor="white")
