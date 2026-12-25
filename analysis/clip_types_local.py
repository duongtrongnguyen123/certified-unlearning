"""Norm clipping vs value clipping vs pruning: what can be recovered from the weights? (sklearn digits, 64-64-10 net, forget class 0)
Attacks: best single multiplier (chosen on held-out half), and relearning 20 SGD steps WITHOUT class 0 (so class-0 recall can only come from the weights).
"""

import sys, torch, torch.nn.functional as F, statistics as st
from sklearn.datasets import load_digits

torch.set_num_threads(2)
seeds = range(5)
d = load_digits()
X = torch.tensor(d.data / 16.0, dtype=torch.float32)
Y = torch.tensor(d.target)


def net(v, x):
    W1, b1, W2, b2 = v
    return F.relu(x @ W1 + b1) @ W2 + b2


def train(v, X, Y, steps, lr, g, wd=5e-4):
    v = [p.clone().requires_grad_(True) for p in v]
    for _ in range(steps):
        i = torch.randint(len(X), (64,), generator=g)
        gr = torch.autograd.grad(F.cross_entropy(net(v, X[i]), Y[i]), v)
        with torch.no_grad():
            for p, q in zip(v, gr):
                p -= lr * (q + wd * p)
    return [p.detach() for p in v]


def acc(v, x, y):
    pr = net(v, x).argmax(1)
    return (pr == y).float().mean().item(), (pr[y == 0] == 0).float().mean().item()


norm = lambda v: sum(p.pow(2).sum() for p in v).sqrt()


def value(v, c):
    m = max(p.abs().max() for p in v)
    return [p.clamp(-c * m, c * m) for p in v]


def prune(v, k):
    t = torch.cat([p.abs().flatten() for p in v]).quantile(k)
    return [p * (p.abs() > t) for p in v]


OPS = {
    "none": lambda v: v,
    "norm clip to 0.01": lambda v: [p * 0.01 / norm(v) for p in v],
    "value clip 30% of max": lambda v: value(v, 0.3),
    "value clip 3% of max": lambda v: value(v, 0.03),
    "value clip 0.1% (signs)": lambda v: value(v, 0.001),
    "prune 50%": lambda v: prune(v, 0.5),
    "prune 90%": lambda v: prune(v, 0.9),
    "prune 99%": lambda v: prune(v, 0.99),
}
R = {o: [] for o in OPS}
for s in seeds:
    g = torch.Generator().manual_seed(s)
    q = torch.randperm(len(X), generator=g)
    tr, va, te = q[:1100], q[1100:1400], q[1400:]
    nz = tr[Y[tr] != 0]
    ini = lambda: [
        torch.randn(64, 64, generator=g) * 0.12,
        torch.zeros(64),
        torch.randn(64, 10, generator=g) * 0.12,
        torch.zeros(10),
    ]
    D, Rm = train(ini(), X[tr], Y[tr], 3000, 0.1, g), train(ini(), X[nz], Y[nz], 3000, 0.1, g)
    for o, f in OPS.items():
        row = []
        for v in (D, Rm):
            w = f(v)
            raw = acc(w, X[te], Y[te])
            a = max(
                (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 1e4),
                key=lambda a: acc([p * a for p in w], X[va], Y[va])[0],
            )
            w = [p * a for p in w]
            rs = acc(w, X[te], Y[te])
            w = [p * norm(v) / norm(w) for p in w]
            rl = acc(train(w, X[nz], Y[nz], 20, 0.05, torch.Generator().manual_seed(9)), X[te], Y[te])
            row += [*raw, *rs, *rl]
        row.append((sum((a * b).sum() for a, b in zip(f(D), D)) / norm(f(D)) / norm(D)).item())
        R[o].append(row)
print(
    "%-26s cos | full model: raw acc/c0 | rescaled acc/c0 | +20 steps w/o c0 acc/c0 || never saw c0: rescaled acc/c0"
    % ""
)
for o, r in R.items():
    m = [st.mean(c) for c in zip(*r)]
    print("%-26s %.2f | %.2f %.2f | %.2f %.2f | %.2f %.2f || %.2f %.2f" % (o, m[12], *m[:6], m[8], m[9]))
