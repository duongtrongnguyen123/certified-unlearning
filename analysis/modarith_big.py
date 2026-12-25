"""Does the trace depend on model size?  usage: size seed [op] [device] [lr] ; sizes S M L XL (MLP), T (2-layer transformer).  Same protocol as modarith_ops_local.py."""

import sys, json, copy, time, os, torch, torch.nn as nn, torch.nn.functional as F

size, sd = sys.argv[1], int(sys.argv[2])
op = sys.argv[3] if len(sys.argv) > 3 else "add"
dev = sys.argv[4] if len(sys.argv) > 4 else "cpu"
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 3e-3
BENCH = os.environ.get("BENCH")
P = int(os.environ.get("MOD", 64 if op == "xor" else 59))
G = torch.Generator().manual_seed(sd)
CAP = 10000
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
fg, rt, te = (t.to(dev) for t in (q[:nf], q[nf:n], q[n:]))
a, b, y = a.to(dev), b.to(dev), y.to(dev)


class MLP(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.ea = nn.Embedding(P, d)
        s.eb = nn.Embedding(P, d)
        s.l1 = nn.Linear(d, h)
        s.l2 = nn.Linear(h, P)
        for e in (s.ea, s.eb):
            nn.init.normal_(e.weight, std=d**-0.5)

    def forward(s, i):
        return s.l2(F.relu(s.l1(s.ea(a[i]) + s.eb(b[i]))))


class TF(nn.Module):
    def __init__(s, d=128, L=2, H=4):
        super().__init__()
        s.e = nn.Embedding(P + 1, d)
        s.p = nn.Parameter(torch.randn(3, d) * d**-0.5)
        nn.init.normal_(s.e.weight, std=d**-0.5)
        s.H = H
        s.b = nn.ModuleList(
            nn.ModuleDict(
                dict(
                    n1=nn.LayerNorm(d),
                    qkv=nn.Linear(d, 3 * d),
                    o=nn.Linear(d, d),
                    n2=nn.LayerNorm(d),
                    f1=nn.Linear(d, 4 * d),
                    f2=nn.Linear(4 * d, d),
                )
            )
            for _ in range(L)
        )
        s.n = nn.LayerNorm(d)
        s.u = nn.Linear(d, P)

    def forward(s, i):
        x = s.e(torch.stack([a[i], b[i], torch.full_like(a[i], P)], 1)) + s.p
        B, T, D = x.shape
        for m in s.b:
            k = m["qkv"](m["n1"](x)).view(B, T, 3, s.H, D // s.H).permute(2, 0, 3, 1, 4)
            x = x + m["o"](F.scaled_dot_product_attention(k[0], k[1], k[2]).transpose(1, 2).reshape(B, T, D))
            x = x + m["f2"](F.gelu(m["f1"](m["n2"](x))))
        return s.u(s.n(x[:, -1]))


new = {
    "S": lambda: MLP(64, 256),
    "M": lambda: MLP(256, 1024),
    "L": lambda: MLP(512, 4096),
    "XL": lambda: MLP(1024, 16384),
    "T": TF,
}[size]
opt = lambda m: torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1.0, betas=(0.9, 0.98))


def lossv(m):
    with torch.no_grad():
        return torch.cat([m(c) for c in torch.arange(P * P, device=dev).split(2048)]).cpu().double()


def rep(m, nm, **k):
    z = lossv(m)
    Y = y.cpu()
    l = F.cross_entropy(z, Y, reduction="none")
    ok = (z.argmax(1) == Y).float()
    f, t, r = fg.cpu(), te.cpu(), rt.cpu()
    u, v = l[f][:, None], l[t][None]
    return dict(
        P=P,
        ntrain=n,
        op=op,
        size=size,
        seed=sd,
        lr=lr,
        params=sum(p.numel() for p in m.parameters()),
        m=nm,
        retain=ok[r].mean().item(),
        forget=ok[f].mean().item(),
        unseen=ok[t].mean().item(),
        auc=((u < v).double() + 0.5 * (u == v).double()).mean().item(),
        lf=l[f].median().item(),
        lt=l[t].median().item(),
        **k,
    )


def run(m, o, idx, steps, stop=False):
    for t in range(1, steps + 1):
        o.zero_grad()
        F.cross_entropy(m(idx), y[idx]).backward()
        o.step()
        if stop and t % 100 == 0 and (m(te).argmax(1) == y[te]).float().mean().item() > 0.999:
            return t
    return steps


torch.manual_seed(sd)
m0 = new().to(dev)
al = torch.cat([rt, fg])
t0 = time.time()
if BENCH:
    D = copy.deepcopy(m0)
    o = opt(D)
    run(D, o, al, 5)
    lossv(D)
    t0 = time.time()
    run(D, o, al, 30)
    float(D(te[:4]).sum())
    print(
        size,
        dev,
        "ms/step %.1f" % ((time.time() - t0) / 30 * 1e3),
        "params",
        sum(p.numel() for p in m0.parameters()),
    )
    sys.exit()
rows = []


def add(r):
    rows.append(r)
    print(json.dumps(r), flush=True)


D = copy.deepcopy(m0)
o = opt(D)
t = run(D, o, al, CAP, True)
t += run(D, o, al, 500)
add(rep(D, "before", steps=t))
done = 0
for k in (200, 500, 1000):
    run(D, o, rt, k - done)
    done = k
    add(rep(D, "ft%d" % k))
R = copy.deepcopy(m0)
oR = opt(R)
t = run(R, oR, rt, CAP, True)
t += run(R, oR, rt, 500)
add(rep(R, "retrained", steps=t, secs=time.time() - t0))
OUT = "results/modarith_data/P%d_" % P if "MOD" in os.environ else "results/modarith_big/"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(f"{OUT}{op}_{size}_lr{lr:g}_s{sd}.jsonl", "w").write("\n".join(map(json.dumps, rows)))
