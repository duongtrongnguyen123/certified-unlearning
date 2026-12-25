"""Figures for design/class_deletion.md results (5 replicates: car, cat, dog, ship, truck)"""

import json, glob, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {}
for f in glob.glob("results/*/*/cu-class-*/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "class" and r["w"] <= 64:
            C[(r["w"], r["n"], r["f"], r["rep"], r["m"])] = r
INK, SEC, RED = "#191919", "#666666", "#dc3c3d"
plt.rcParams.update(
    {
        "font.family": "Helvetica Neue",
        "text.color": INK,
        "axes.labelcolor": SEC,
        "xtick.color": SEC,
        "ytick.color": SEC,
        "axes.edgecolor": "#cccccc",
    }
)
v = lambda w, n, f, m, q: np.array([C[(w, n, f, s, m)][q] for s in range(5)]) * 100


def clean(ax):
    [ax.spines[s].set_visible(False) for s in ("top", "right")]
    ax.tick_params(length=0, labelsize=10.5)


fig, ax = plt.subplots(figsize=(9.6, 5.9))
fig.subplots_adjust(left=0.09, right=0.76, top=0.8, bottom=0.12)
for w, c, t in (
    (8, "#84b9f3", "0,18 triệu"),
    (16, "#519ced", "0,7 triệu"),
    (32, "#2370cd", "2,8 triệu"),
    (64, "#0e3d7e", "11,2 triệu"),
):
    P = sorted(
        (C[(w, n, f, 0, "R")]["left"], v(w, n, f, "R", "rec").mean())
        for n in (500, 1500, 4500)
        for f in (0.9, 0.5)
    )
    x, y = zip(*P)
    ax.plot(x, y, "-o", color=c, lw=2, ms=7, mec="white", mew=1.5)
    ax.text(
        x[-1] * 1.1,
        y[-1] + {8: -0.5, 16: -0.5, 32: -1.2, 64: 2.6}[w],
        f"{t} trọng số",
        va="center",
        fontsize=10.5,
        color=SEC,
    )
ax.set_xscale("log")
ax.set_xticks([50, 150, 250, 450, 750, 2250], ["50", "150", "250", "450", "750", "2.250"])
ax.minorticks_off()
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.grid(axis="y", color="#ececec", lw=1)
ax.set_axisbelow(True)
clean(ax)
ax.set_xlabel("Số ảnh của lớp còn lại sau khi xoá", fontsize=11)
fig.text(0.09, 0.93, "Đích cần đạt phụ thuộc vào số ảnh còn lại của lớp", fontsize=15.5, fontweight="bold")
fig.text(
    0.09,
    0.865,
    "Tỉ lệ nhận ra lớp đó của mô hình huấn luyện lại từ đầu. CIFAR-10, trung bình 5 lớp. Xoá hết ảnh (còn 0) thì luôn là 0%.",
    fontsize=10.8,
    color=SEC,
)
fig.savefig("figures/class_target.png", dpi=150, facecolor="white")
plt.close(fig)
M = [
    ("R2", "Huấn luyện lại lần hai"),
    ("ft_hi", "Học tiếp, tốc độ cao"),
    ("ft_lo", "Học tiếp, tốc độ thấp"),
    ("rl", "Dạy nhãn sai"),
    ("mask", "Cấm nói tên lớp"),
    ("op", "Thu nhỏ + nhiễu (ε = 1)"),
    ("scratch", "Mạng chưa học, học ngắn"),
]
fig, axs = plt.subplots(1, 3, figsize=(15, 6))
fig.subplots_adjust(left=0.155, right=0.985, top=0.7, bottom=0.13, wspace=0.1)
for ax, (n, f, q, t, sub) in zip(
    axs,
    (
        (4500, 0.9, "rec", "Xoá 90%", "Tỉ lệ nhận ra lớp đó"),
        (4500, 1.0, "rec", "Xoá 100%", "Tỉ lệ nhận ra lớp đó"),
        (4500, 1.0, "prec", "Xoá 100%, rồi khơi lại", "Nhận ra sau khi dạy lại lớp cuối với 50 ảnh mỗi lớp"),
    ),
):
    R = v(64, n, f, "R", q)
    ax.axvline(0, color=RED, lw=2)
    ax.text(2, -0.78, f"đích (trung bình {R.mean():.0f}%)", fontsize=11, va="center")
    for i, (m, _) in enumerate(M):
        z = v(64, n, f, m, q) - R
        ax.plot(z, [i] * 5, "o", color="#9dc8f7", ms=6.5, mec="white", mew=0.8, zorder=3)
        ax.plot(z.mean(), i, "o", color="#1757ac", ms=11, mec="white", mew=1.6, zorder=4)
        a = round(z.mean())
        ax.text(
            z.max() + 4 if z.max() < 72 else z.min() - 4,
            i,
            f"{a:+d}".replace("-", "−") if a else "0",
            va="center",
            ha="left" if z.max() < 72 else "right",
            fontsize=11,
            color=INK,
            bbox=dict(fc="white", ec="none", pad=0.8),
            zorder=5,
        )
    ax.set_xlim(-95, 95)
    ax.set_ylim(len(M) - 0.5, -1.15)
    ax.set_xticks([-50, 0, 50], ["−50", "0", "+50"])
    ax.set_yticks(range(len(M)), [b for _, b in M] if ax is axs[0] else [""] * len(M))
    ax.grid(axis="x", color="#ececec")
    ax.set_axisbelow(True)
    clean(ax)
    ax.spines["left"].set_visible(False)
    ax.set_title(t + "\n", loc="left", fontsize=13, fontweight="bold", color=INK)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=10.5, color=SEC)
    ax.set_xlabel("quên quá nhiều   |   chênh so với đích (điểm %)   |   còn nhớ", fontsize=10)
axs[0].tick_params(axis="y", labelsize=11.5, labelcolor=INK)
fig.text(0.015, 0.93, "Không nhận ra lớp đó chưa đủ để nói là đã quên", fontsize=16.5, fontweight="bold")
fig.text(
    0.015,
    0.875,
    "CIFAR-10, ResNet-18 11,2 triệu trọng số, lớp có 4.500 ảnh. Chấm đậm: trung bình; chấm nhạt: từng lớp trong 5 lớp. Vạch đỏ: mô hình huấn luyện lại của chính lớp đó.",
    fontsize=11,
    color=SEC,
)
fig.savefig("figures/class_methods.png", dpi=150, facecolor="white")
