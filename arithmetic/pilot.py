import sys, time, torch, torch.nn.functional as F
from tasks import *

name, frac, d, h, L, lr, wd, T = (
    sys.argv[1],
    float(sys.argv[2]),
    int(sys.argv[3]),
    int(sys.argv[4]),
    int(sys.argv[5]),
    float(sys.argv[6]),
    float(sys.argv[7]),
    int(sys.argv[8]),
)
dev = sys.argv[9]
torch.set_num_threads(2)
X, Y, V, C = table(name, dev)
n = len(Y)
q = torch.randperm(n, generator=torch.Generator().manual_seed(99)).to(dev)
tr, te = q[: int(frac * n)], q[int(frac * n) :][:3000]
torch.manual_seed(99)
m = Net(X.shape[1], V, C, d, h, L).to(dev)
o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
t0 = time.time()
R = []
for t in range(1, T + 1):
    o.zero_grad()
    l = F.cross_entropy(m(X[tr]), Y[tr])
    l.backward()
    o.step()
    if t % (T // 8) == 0:
        with torch.no_grad():
            R.append(
                (
                    t,
                    round((m(X[tr[:3000]]).argmax(1) == Y[tr[:3000]]).float().mean().item(), 2),
                    round((m(X[te]).argmax(1) == Y[te]).float().mean().item(), 2),
                )
            )
    if time.time() - t0 > 95:
        break
print(
    " ".join(sys.argv[1:8]),
    "params",
    sum(p.numel() for p in m.parameters()),
    "ms/step %.0f" % ((time.time() - t0) / t * 1e3),
    "(step, train, unseen)",
    R,
    flush=True,
)
