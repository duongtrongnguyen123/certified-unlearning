"""Unlearning a + b mod 59: memorised (step 300) vs rule learned (step 2500).  usage: seed
D = trained on all training pairs, R = trained without the forget pairs (10%).  Unlearning: ft = keep training on retain; ga = retain loss minus capped forget loss
until forget accuracy is ~R's memorised level; clip = all weights x 0.01; wipe = clip + noise at the paper's SNR (0.006).
Attack: rescale to |D|, then relearn HALF of the forget pairs (+retain) and test on the OTHER half: recovery there can only come from the weights or the rule.
"""

import sys, json, copy, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(2)
sd = int(sys.argv[1])
P = 59
G = torch.Generator().manual_seed(sd)
a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
a, b = a.flatten(), b.flatten()
y = (a + b) % P
q = torch.randperm(P * P, generator=G)
n = P * P // 2
nf = n // 10
fg, rt, te = q[:nf], q[nf:n], q[n:]
f1, f2 = fg[: nf // 2], fg[nf // 2 :]


class Net(nn.Module):
    def __init__(s, d=64, h=256):
        super().__init__()
        s.ea = nn.Embedding(P, d)
        s.eb = nn.Embedding(P, d)
        s.l1 = nn.Linear(d, h)
        s.l2 = nn.Linear(h, P)
        for e in (s.ea, s.eb):
            nn.init.normal_(e.weight, std=d**-0.5)

    def forward(s, i):
        return s.l2(F.relu(s.l1(s.ea(a[i]) + s.eb(b[i]))))


opt_ = lambda m, lr=3e-3, wd=1.0: torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
acc = lambda m, i: (m(i).argmax(1) == y[i]).float().mean().item()
size = lambda m: sum(p.pow(2).sum() for p in m.parameters()).sqrt().item()


def scale(m, c):
    m = copy.deepcopy(m)
    with torch.no_grad():
        [p.mul_(c) for p in m.parameters()]
    return m


def fit(m, idx, steps, snaps=(), **k):
    o = opt_(m, **k)
    out = {}
    for t in range(1, steps + 1):
        o.zero_grad()
        F.cross_entropy(m(idx), y[idx]).backward()
        o.step()
        if t in snaps:
            out[t] = copy.deepcopy(m)
    return out or m


def ga(m):
    m = copy.deepcopy(m)
    o = opt_(m, 1e-3, 0.0)
    t = 0
    while acc(m, fg) > 0.03 and t < 500:
        o.zero_grad()
        (F.cross_entropy(m(rt), y[rt]) - 0.3 * F.cross_entropy(m(fg), y[fg]).clamp(max=8)).backward()
        o.step()
        t += 1
    return m


def wipe(m):
    m = scale(m, 0.01)
    s = size(m) / (0.006 * sum(p.numel() for p in m.parameters()) ** 0.5)
    with torch.no_grad():
        [p.add_(s * torch.randn(p.shape, generator=G)) for p in m.parameters()]
    return m


torch.manual_seed(sd)
m0 = Net()
tr = torch.cat([rt, fg])
D = fit(copy.deepcopy(m0), tr, 2500, (300, 2500))
R = fit(copy.deepcopy(m0), rt, 2500, (300, 2500))
for st in (300, 2500):
    d, r = D[st], R[st]
    for name, m in (
        ("D", d),
        ("R", r),
        ("ft", fit(copy.deepcopy(d), rt, 200)),
        ("ga", ga(d)),
        ("clip", scale(d, 0.01)),
        ("wipe", wipe(d)),
    ):
        w = scale(m, size(d) / size(m))
        rs = acc(w, f2)
        rows = []
        for k in (10, 40):
            rows.append(acc(fit(copy.deepcopy(w), torch.cat([rt, f1]), k, lr=1e-3, wd=0.0), f2))
        print(
            json.dumps(
                dict(
                    seed=sd,
                    stage=st,
                    m=name,
                    retain=acc(m, rt),
                    forget=acc(m, fg),
                    unseen=acc(m, te),
                    rescaled_f2=rs,
                    rl10=rows[0],
                    rl40=rows[1],
                )
            )
        )
