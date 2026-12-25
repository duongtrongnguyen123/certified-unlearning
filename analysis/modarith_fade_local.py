"""Train on all pairs until step S0, then on the retain pairs only. Does the trace of the forget pairs vanish?  usage: seed S0 extra_steps [weight decay in the retain-only phase, default 1.0]"""

import sys, json, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
sd, S0, EX = map(int, sys.argv[1:4])
WD2 = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
P = 59
G = torch.Generator().manual_seed(sd)
a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
a, b = a.flatten(), b.flatten()
y = (a + b) % P
q = torch.randperm(P * P, generator=G)
n = P * P // 2
nf = n // 10
fg, rt, te = q[:nf], q[nf:n], q[n:]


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


torch.manual_seed(sd)
m = Net()
al = torch.cat([rt, fg])
o = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))
for t in range(S0 + EX + 1):
    k = t - S0
    if k == 0:
        o.param_groups[0]["weight_decay"] = WD2
    if k in (0, 10, 30, 100, 200, 300, 500, 1000, 2000):
        with torch.no_grad():
            lf, lu = (F.cross_entropy(m(i).double(), y[i], reduction="none") for i in (fg, te))
            r = lambda i: (m(i).argmax(1) == y[i]).float().mean().item()
            print(
                json.dumps(
                    dict(
                        S0=S0,
                        wd=WD2,
                        k=k,
                        norm=sum(p.pow(2).sum() for p in m.parameters()).sqrt().item(),
                        lf=lf.median().item(),
                        lu=lu.median().item(),
                        forget=r(fg),
                        unseen=r(te),
                        auc=((lf[:, None] < lu[None]).double() + 0.5 * (lf[:, None] == lu[None]).double())
                        .mean()
                        .item(),
                    )
                ),
                flush=True,
            )
    idx = al if k < 0 else rt
    o.zero_grad()
    F.cross_entropy(m(idx), y[idx]).backward()
    o.step()
