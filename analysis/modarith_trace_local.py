"""Do the forget pairs leave a trace once the rule is learned (accuracy 100% everywhere)?  usage: seed D|R
Membership test per pair: is the loss on forget pairs lower than on never-seen pairs? AUC 0.5 = no trace in the outputs.
"""

import sys, json, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
sd, who = int(sys.argv[1]), sys.argv[2]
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
idx = torch.cat([rt, fg]) if who == "D" else rt
o = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))
for t in range(1, 5001):
    o.zero_grad()
    F.cross_entropy(m(idx), y[idx]).backward()
    o.step()
    if t in (300, 1000, 1500, 2000, 2500, 3500, 5000):
        with torch.no_grad():
            lf, lu = (F.cross_entropy(m(i).double(), y[i], reduction="none") for i in (fg, te))
            r = lambda i: (m(i).argmax(1) == y[i]).float().mean().item()
            auc = ((lf[:, None] < lu[None]).double() + 0.5 * (lf[:, None] == lu[None]).double()).mean().item()
            print(
                json.dumps(
                    dict(
                        seed=sd,
                        who=who,
                        step=t,
                        forget=r(fg),
                        unseen=r(te),
                        auc=auc,
                        lf=lf.median().item(),
                        lu=lu.median().item(),
                    )
                ),
                flush=True,
            )
