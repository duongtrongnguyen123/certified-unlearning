"""Does the grokked adder 'understand'?  (1) Fourier structure of embeddings, (2) teach one false fact 1+3=5: is it accepted, does anything else change?  usage: seed"""

import sys, copy, torch, torch.nn as nn, torch.nn.functional as F, numpy as np

torch.set_num_threads(2)
sd = int(sys.argv[1])
P = 59
G = torch.Generator().manual_seed(sd)
a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
a, b = a.flatten(), b.flatten()
y = (a + b) % P
q = torch.randperm(P * P, generator=G)
n = P * P // 2
tr, te = q[:n], q[n:]


class Net(nn.Module):
    def __init__(s, d=64, h=256):
        super().__init__()
        s.ea = nn.Embedding(P, d)
        s.eb = nn.Embedding(P, d)
        s.l1 = nn.Linear(d, h)
        s.l2 = nn.Linear(h, P)

    def forward(s, i):
        return s.l2(F.relu(s.l1(s.ea(a[i]) + s.eb(b[i]))))


D = Net()
D.load_state_dict(torch.load(f"results/modarith/add_s{sd}.pt")["D"])


def spec(W):
    f = np.abs(np.fft.rfft((W - W.mean(0)).numpy(), axis=0)[1:]) ** 2
    p = np.sort(f.sum(1) / f.sum())[::-1]
    return "top3 freq %.2f top5 %.2f" % (p[:3].sum(), p[:5].sum())


print(
    "seed",
    sd,
    "embedding power of 29 freqs: trained",
    spec(D.ea.weight.data),
    "| random",
    spec(torch.randn(P, 64)),
)
L = 1 * P + 3
M = 3 * P + 1
print("pair (1,3) in training:", bool((tr == L).any()), " D says 1+3 =", D(torch.tensor([L])).argmax().item())
opt = lambda m, wd: torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=wd, betas=(0.9, 0.98))
others = torch.cat([te[te != L], tr[tr != L]])
same = torch.tensor([i for i in range(P * P) if y[i] == 4 and i != L])


def show(m, t, nm):
    with torch.no_grad():
        o = m(torch.arange(P * P))
        g = o.argmax(1)
        p = o.softmax(1)
        print(
            f"  {nm:22s} step {t:4d}: 1+3={g[L].item()} (p(5)={p[L,5]:.2f})  3+1={g[M].item()}  other sums to 4 right {(g[same]==4).float().mean():.3f}  all other pairs right {(g[others]==y[others]).float().mean():.4f}"
        )


for nm, keep in (("false fact + real table", True), ("only the false fact", False)):
    m = copy.deepcopy(D)
    o = opt(m, 1.0 if keep else 0.0)
    yy = y.clone()
    yy[L] = 5
    base = tr[tr != L]
    first = None
    for t in range(1, 2001 if keep else 201):
        o.zero_grad()
        l = F.cross_entropy(m(torch.tensor([L])), yy[[L]]) * (1 / len(base) if keep else 1.0)
        l = l + (F.cross_entropy(m(base), y[base]) if keep else 0.0)
        l.backward()
        o.step()
        if first is None and m(torch.tensor([L])).argmax().item() == 5:
            first = t
            show(m, t, nm + " *first")
        if t in (10, 50, 200, 2000):
            show(m, t, nm)
# from scratch with the false fact in the table from the start, seen once per epoch like every other pair
torch.manual_seed(sd)
m = Net()
[nn.init.normal_(e.weight, std=1 / 8) for e in (m.ea, m.eb)]
o = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))
yy = y.clone()
yy[L] = 5
idx = torch.cat([tr[tr != L], torch.tensor([L])])
for t in range(1, 5001):
    o.zero_grad()
    F.cross_entropy(m(idx), yy[idx]).backward()
    o.step()
    if t in (300, 2500, 5000):
        show(m, t, "from scratch, with lie")
