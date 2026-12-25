"""Forget 10% of the training pairs after the rule is learned, for several operations.  usage: op seed
add/sub/mul are mod 59; xor is bitwise on 0..63.  D = trained on all training pairs, R = without the forget pairs, ft = D + k steps on the remaining pairs.
Saves per-cell loss grids (float64, so near-zero losses are resolved) and weights to results/modarith/."""

import sys, json, copy, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)
op, sd = sys.argv[1], int(sys.argv[2])
P = 64 if op == "xor" else 59
G = torch.Generator().manual_seed(sd)
CAP = 6000
a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
a, b = a.flatten(), b.flatten()
y = {
    "add": lambda: (a + b) % P,
    "sub": lambda: (a - b) % P,
    "mul": lambda: (a * b) % P,
    "xor": lambda: a ^ b,
}[op]()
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


opt = lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))
acc = lambda m, i: (m(i).argmax(1) == y[i]).float().mean().item()


def run(m, o, idx, steps, stop=False):
    for t in range(1, steps + 1):
        o.zero_grad()
        F.cross_entropy(m(idx), y[idx]).backward()
        o.step()
        if stop and t % 100 == 0 and acc(m, te) > 0.999:
            return t
    return steps


def loss(m):
    with torch.no_grad():
        return F.cross_entropy(m(torch.arange(P * P)).double(), y, reduction="none")


def auc(l):
    u, v = l[fg][:, None], l[te][None]
    return ((u < v).double() + 0.5 * (u == v).double()).mean().item()


def rep(m, nm, **k):
    l = loss(m)
    grids[nm] = l.numpy().reshape(P, P)
    return dict(
        op=op, seed=sd, m=nm, retain=acc(m, rt), forget=acc(m, fg), unseen=acc(m, te), auc=auc(l), **k
    )


grids, rows = {}, []
torch.manual_seed(sd)
m0 = Net()
al = torch.cat([rt, fg])
D = copy.deepcopy(m0)
o = opt(D)
run(D, o, al, 300)
rows.append(rep(D, "memorised"))
t = 300 + run(D, o, al, CAP - 300, True)
t += run(D, o, al, 500)
rows.append(rep(D, "before", steps=t))
R = copy.deepcopy(m0)
oR = opt(R)
tR = run(R, oR, rt, CAP, True)
tR += run(R, oR, rt, 500)
rows.append(rep(R, "retrained", steps=tR))
torch.save({"D": D.state_dict(), "R": R.state_dict()}, f"results/modarith/{op}_s{sd}.pt")
done = 0
for k in (200, 1000):
    run(D, o, rt, k - done)
    done = k
    rows.append(rep(D, "ft%d" % k))
np.savez_compressed(f"results/modarith/{op}_s{sd}.npz", forget=fg.numpy(), test=te.numpy(), **grids)
open(f"results/modarith/{op}_s{sd}.jsonl", "w").write("\n".join(map(json.dumps, rows)))
