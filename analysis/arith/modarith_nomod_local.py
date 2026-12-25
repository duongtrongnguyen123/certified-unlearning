"""Same small MLP, answers WITHOUT the modulo (a+b in 0..116, a*b in 0..3364).  usage: op seed"""

import sys, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
op, sd = sys.argv[1], int(sys.argv[2])
P = 59
G = torch.Generator().manual_seed(sd)
a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
a, b = a.flatten(), b.flatten()
v = {"add": a + b, "mul": a * b, "addmod": (a + b) % P}[op]
vals, y = torch.unique(v, return_inverse=True)
K = len(vals)
q = torch.randperm(P * P, generator=G)
n = P * P // 2
tr, te = q[:n], q[n:]
cnt = torch.bincount(y[tr], minlength=K)
torch.manual_seed(sd)
E1, E2, l1, l2 = nn.Embedding(P, 64), nn.Embedding(P, 64), nn.Linear(64, 256), nn.Linear(256, K)
[nn.init.normal_(e.weight, std=1 / 8) for e in (E1, E2)]
f = lambda i: l2(F.relu(l1(E1(a[i]) + E2(b[i]))))
o = torch.optim.AdamW(
    [p for m in (E1, E2, l1, l2) for p in m.parameters()], lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98)
)
print(
    op,
    "seed",
    sd,
    "answers possible",
    K,
    "| never in training",
    (cnt == 0).sum().item(),
    "| hidden pairs whose answer never appeared in training: %.1f%%"
    % (100 * (cnt[y[te]] == 0).float().mean().item()),
)
for t in range(1, 6001 if K < 200 else 4001):
    o.zero_grad()
    F.cross_entropy(f(tr), y[tr]).backward()
    o.step()
    if t in (300, 1000, 2000, 4000, 6000):
        with torch.no_grad():
            g = f(te).argmax(1) == y[te]
            c = cnt[y[te]]
            s = v[te]
            off = (vals[f(te).argmax(1)] - s).abs().float()
        m = lambda k: "%.2f" % g[k].float().mean().item() if k.any() else "-"
        print(
            f"  step {t}: train {(f(tr).argmax(1)==y[tr]).float().mean():.2f} hidden {m(c>=0)} | by times the answer was seen: 0:{m(c==0)} 1-2:{m((c>0)&(c<3))} 3-9:{m((c>2)&(c<10))} 10+:{m(c>9)} | median error when wrong {off[~g].median().item() if (~g).any() else 0}",
            flush=True,
        )
