"""Can a small net learn a (op) b mod P from half of the table?  usage: modarith_local.py op seconds"""

import sys, time, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(2)
op, budget = sys.argv[1], float(sys.argv[2])
P = 59
torch.manual_seed(0)
a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
a, b = a.flatten(), b.flatten()
y = {"add": a + b, "sub": a - b, "mul": a * b}[op] % P
perm = torch.randperm(P * P)
n = len(perm) // 2
tr, te = perm[:n], perm[n:]


class Net(nn.Module):
    def __init__(s, d=64, h=256):
        super().__init__()
        s.ea = nn.Embedding(P, d)
        s.eb = nn.Embedding(P, d)
        s.l1 = nn.Linear(d, h)
        s.l2 = nn.Linear(h, P)
        for e in (s.ea, s.eb):
            nn.init.normal_(e.weight, std=d**-0.5)

    def forward(s, a, b):
        return s.l2(F.relu(s.l1(s.ea(a) + s.eb(b))))


m = Net()
opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))
t0 = time.time()
hist = []
step = 0
nxt = 1
while time.time() - t0 < budget:
    opt.zero_grad()
    F.cross_entropy(m(a[tr], b[tr]), y[tr]).backward()
    opt.step()
    step += 1
    if step == nxt or step % 2000 == 0:
        with torch.no_grad():
            ac = [(m(a[i], b[i]).argmax(1) == y[i]).float().mean().item() for i in (tr, te)]
        hist.append((step, *ac))
        nxt = max(nxt * 3, nxt + 1) if step == nxt else nxt
        if ac[1] > 0.999:
            break
print(
    op,
    f"params {sum(p.numel() for p in m.parameters())} train pairs {n} chance {1/P:.3f} time {time.time()-t0:.0f}s |",
    "  ".join(f"step {s}: train {x:.2f} test {z:.2f}" for s, x, z in hist[:8] + hist[8:][-4:]),
)
