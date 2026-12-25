"""Print-size versions (A4 text width) of two figures for report/: no in-figure titles (captions carry them), fonts readable at 15 cm."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

s = open("analysis/class_deletion/class_fig.py").read()
exec(s[: s.index("fig, ax = plt.subplots(figsize=(9.6")])
M = [
    ("R2", "Huấn luyện lại lần hai"),
    ("ft_hi", "Học tiếp, tốc độ cao"),
    ("ft_lo", "Học tiếp, tốc độ thấp"),
    ("rl", "Dạy nhãn sai"),
    ("mask", "Cấm đầu ra của lớp"),
    ("op", "Giảm trọng số + nhiễu"),
    ("scratch", "Mạng chưa từng học"),
]
fig, axs = plt.subplots(1, 3, figsize=(8.2, 4.1))
fig.subplots_adjust(left=0.225, right=0.99, top=0.86, bottom=0.17, wspace=0.09)
for ax, (f, q, t) in zip(
    axs, ((0.9, "rec", "Xoá 90%"), (1.0, "rec", "Xoá 100%"), (1.0, "prec", "Xoá 100%, dạy lại tầng cuối"))
):
    R = v(64, 4500, f, "R", q)
    ax.axvline(0, color=RED, lw=1.8)
    ax.text(3, -0.8, f"mục tiêu {R.mean():.0f}%", fontsize=10, va="center")
    for i, (m, _) in enumerate(M):
        z = v(64, 4500, f, m, q) - R
        ax.plot(z, [i] * 5, "o", color="#9dc8f7", ms=4.5, mec="white", mew=0.6, zorder=3)
        ax.plot(z.mean(), i, "o", color="#1757ac", ms=7.5, mec="white", mew=1.1, zorder=4)
        a = round(z.mean())
        r = z.max() < 55
        neg = z.max() < -5
        if z.max() > 55:
            ax.text(z.mean(), i - 0.5, f"{a:+d}", va="center", ha="center", fontsize=10.5, zorder=5)
            continue
        ax.text(
            z.min() - 6 if (not r or neg and z.min() > -60) else z.max() + 6,
            i,
            f"{a:+d}".replace("-", "−") if a else "0",
            va="center",
            ha="right" if (not r or neg and z.min() > -60) else "left",
            fontsize=10.5,
            zorder=5,
        )
    ax.set_xlim(-100, 100)
    ax.set_ylim(len(M) - 0.5, -1.25)
    ax.set_xticks([-50, 0, 50], ["−50", "0", "+50"])
    ax.set_yticks(range(len(M)), [b for _, b in M] if ax is axs[0] else [""] * len(M))
    ax.grid(axis="x", color="#ececec")
    ax.set_axisbelow(True)
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.set_title(t, loc="left", fontsize=11.5, fontweight="bold", color=INK)
axs[0].tick_params(axis="y", labelsize=10.5, labelcolor=INK)
fig.text(
    0.61,
    0.03,
    "chênh so với mục tiêu, điểm %   (âm: quên quá nhiều, dương: còn nhớ)",
    ha="center",
    fontsize=10.5,
    color=SEC,
)
fig.savefig("report/images/class_methods.png", dpi=220, facecolor="white")
plt.close(fig)
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

DV = LinearSegmentedColormap.from_list("dv", ["#c2570c", "#f0a566", "#efefef", "#6aabf1", "#1757ac"])
Z = 20
d = np.load("results/modarith/add_s0.npz")


def grid(
    ax, m
):  # colour = share of never-seen pairs the model is less sure about, centred at 50%; every answer is right
    L = d[m].flatten()
    P = 59
    u = np.sort(L[d["test"]])
    hi, lo = np.searchsorted(u, L, "right"), np.searchsorted(u, L, "left")
    r = ((len(u) - hi) + 0.5 * (hi - lo)) / len(u)
    k = np.zeros(P * P, int)
    k[d["test"]] = 1
    k[d["forget"]] = 2
    for a in range(Z):
        for b in range(Z):
            q = a * P + b
            if k[q] == 0:
                ax.plot(b + 0.5, a + 0.5, "o", ms=1.8, color="#bdbdbd", mew=0)
            else:
                ax.add_patch(Rectangle((b + 0.06, a + 0.06), 0.88, 0.88, fc=DV(r[q]), ec="none"))
            if k[q] == 2:
                ax.add_patch(Rectangle((b + 0.03, a + 0.03), 0.94, 0.94, fc="none", ec=INK, lw=2, zorder=4))
    ax.set(xlim=(-0.1, Z + 0.1), ylim=(Z + 0.1, -0.1), aspect="equal")
    T = [0.5, 5.5, 10.5, 15.5]
    ax.set_xticks(T, [0, 5, 10, 15], fontsize=9)
    ax.set_yticks(T, [0, 5, 10, 15], fontsize=9)
    ax.tick_params(length=0)
    [x.set_visible(False) for x in ax.spines.values()]
    return r[d["forget"]].mean()


fig, axs = plt.subplots(2, 2, figsize=(7.4, 8.5))
fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.13, wspace=0.1, hspace=0.2)
for ax, (m, t) in zip(
    axs.flat,
    (
        ("before", "Trước khi quên"),
        ("ft200", "Học tiếp 200 bước"),
        ("ft1000", "Học tiếp 1.000 bước"),
        ("retrained", "Huấn luyện lại (mục tiêu)"),
    ),
):
    a = grid(ax, m)
    ax.text(0, -1.75, t, fontsize=12, fontweight="bold")
    ax.text(0, -0.6, f"AUC của các cặp đã xoá: {100*a:.0f}%", fontsize=10.5, color=SEC)
ax = fig.add_axes([0, 0, 1, 0.1])
ax.axis("off")
ax.set(xlim=(0, 7.4), ylim=(0, 0.85))
q = 0.18
tx = lambda x, y, t: ax.text(x, y, t, va="center", fontsize=10.5, color=SEC)
for x0, dx, lab, e in ((0.45, 0, "cặp đã xoá", INK), (2.3, 0, "cặp kiểm tra, chưa từng học", "none")):
    for n, c in enumerate(("#f0a566", "#efefef", "#6aabf1")):
        ax.add_patch(Rectangle((x0 + n * 0.22, 0.62 - q / 2), q, q, fc=c, ec=e, lw=1.6))
    tx(x0 + 0.74, 0.62, lab)
ax.plot(5.55, 0.62, "o", ms=2.6, color="#bdbdbd", mew=0)
tx(5.68, 0.62, "cặp giữ lại để học")
tx(0.45, 0.22, "So với cặp kiểm tra:   kém chắc hơn")
for k in np.linspace(0, 1, 60):
    ax.add_patch(Rectangle((3.45 + 1.5 * k, 0.22 - q / 2), 0.03, q, fc=DV(k), ec="none"))
tx(5.1, 0.22, "chắc chắn hơn")
fig.savefig("report/images/arith_grid_add_vi.png", dpi=200, facecolor="white")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.4, 4.3))
fig.subplots_adjust(left=0.09, right=0.8, top=0.97, bottom=0.14)
for w, c, t, dy in (
    (8, "#84b9f3", "0,18 triệu", -1),
    (16, "#519ced", "0,7 triệu", -2),
    (32, "#2370cd", "2,8 triệu", -0.8),
    (64, "#0e3d7e", "11,2 triệu", 4.2),
):
    P = sorted(
        (C[(w, n, f, 0, "R")]["left"], v(w, n, f, "R", "rec").mean())
        for n in (500, 1500, 4500)
        for f in (0.9, 0.5)
    )
    x, y = zip(*P)
    ax.plot(x, y, "-o", color=c, lw=2, ms=7, mec="white", mew=1.4, clip_on=False)
    ax.text(x[-1] * 1.12, y[-1] + dy, t, va="center", fontsize=10.5, color=SEC)
ax.text(2250 * 1.12, 99, "Số trọng số", fontsize=10.5, color=INK, va="center")
ax.set_xscale("log")
ax.set_xticks([50, 150, 250, 450, 750, 2250], ["50", "150", "250", "450", "750", "2.250"])
ax.minorticks_off()
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.grid(axis="y", color="#ececec")
ax.set_axisbelow(True)
clean(ax)
ax.set_xlabel("Số ảnh của lớp còn lại sau khi xoá", fontsize=11)
fig.savefig("report/images/class_target.png", dpi=220, facecolor="white")
