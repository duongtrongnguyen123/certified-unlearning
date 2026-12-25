"""Grid of DESIGN_size_vs_data.md.  usage: W N seed device   (PILOT=1: only train D and report when the rule is learned)"""

import sys, json, copy, time, os, torch, torch.nn as nn, torch.nn.functional as F

W, N, sd, dev = int(float(sys.argv[1])), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
P, NF, NT, LR, CAP = 127, 300, 3000, 3e-3, 15000
G = torch.Generator().manual_seed(1000 + sd)
q = torch.randperm(P * P, generator=G).to(dev)
te, pool = q[:NT], q[NT:]
fg, rt = pool[:NF], pool[NF:N]
al = pool[:N]  # nested in N; fg and te identical for every W, N
A = torch.arange(P * P, device=dev)
a, b = A // P, A % P
y = (a + b) % P
h = 8
cnt = lambda h: 2 * P * (h // 4) + (h // 4) * h + h + h * P + P
while cnt(h + 4) <= W:
    h += 4


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        d = h // 4
        s.ea, s.eb, s.l1, s.l2 = nn.Embedding(P, d), nn.Embedding(P, d), nn.Linear(d, h), nn.Linear(h, P)
        [nn.init.normal_(e.weight, std=d**-0.5) for e in (s.ea, s.eb)]

    def forward(s, i):
        return s.l2(F.relu(s.l1(s.ea(a[i]) + s.eb(b[i]))))


mk = lambda m: torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1.0, betas=(0.9, 0.98))
acc = lambda m, i: (m(i).argmax(1) == y[i]).float().mean().item()


def step(m, o, idx):
    o.zero_grad()
    F.cross_entropy(m(idx), y[idx]).backward()
    o.step()


FIX = int(os.environ.get("FIX", 0))


def learn(m, o, idx):
    if FIX:
        first = None
        for t in range(1, FIX + 1):
            step(m, o, idx)
            if first is None and t % 100 == 0:
                with torch.no_grad():
                    first = t if acc(m, te) > 0.999 else None
        return first
    for t in range(1, CAP + 1):
        step(m, o, idx)
        if t % 100 == 0:
            with torch.no_grad():
                ok = acc(m, te) > 0.999
            if ok:
                return t
    return None


def rep(m, nm, **k):
    with torch.no_grad():
        L = lambda i: F.cross_entropy(m(i).cpu().double(), y[i].cpu(), reduction="none")
        u, v = L(fg), L(te)
    c = (u[:, None] < v[None]).double() + 0.5 * (u[:, None] == v[None]).double()
    with torch.no_grad():
        return dict(
            W=sum(p.numel() for p in m.parameters()),
            Wt=W,
            N=N,
            seed=sd,
            m=nm,
            auc=c.mean().item(),
            G=(v.median().log10() - u.median().log10()).item(),
            lf=u.median().item(),
            lt=v.median().item(),
            af=acc(m, fg),
            at=acc(m, te),
            ar=acc(m, rt),
            **k,
        )


torch.manual_seed(sd)
m0 = Net().to(dev)
t0 = time.time()
D = copy.deepcopy(m0)
oD = mk(D)
tD = learn(D, oD, al)
if os.environ.get("PILOT"):
    print(json.dumps(dict(W=W, N=N, h=h, learned_at=tD, secs=round(time.time() - t0), unseen=acc(D, te))))
    sys.exit()
for _ in range(0 if FIX else 500):
    step(D, oD, al)
R = copy.deepcopy(m0)
oR = mk(R)
tR = learn(R, oR, rt)
[step(R, oR, rt) for _ in range(0 if FIX else 500)]
full = FIX or (tR or CAP) + 500
rows = [rep(D, "before", learned=tD), rep(R, "retrained", learned=tR)]
marks = [
    (200, "s200"),
    (round(0.1 * full), "r10"),
    (round(0.25 * full), "r25"),
    (1000, "s1000"),
]  # a list: two marks may fall on the same step
for t in range(1, max(k for k, _ in marks) + 1):
    step(D, oD, rt)
    rows += [rep(D, nm, step=t) for k, nm in marks if k == t]
rows[-1]["secs"] = time.time() - t0
os.makedirs("results/size_vs_data", exist_ok=True)
open(f"results/size_vs_data/W{W}_N{N}_s{sd}.jsonl", "w").write("\n".join(map(json.dumps, rows)))
print(W, N, sd, "ok", tD, tR)
