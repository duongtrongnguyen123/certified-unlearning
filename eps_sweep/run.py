"""design/eps_sweep.md. Self-contained, no dataset, no internet. Resumable: results.jsonl next to this file; finished (op,size,seed) units are skipped.
usage: python run.py [--smoke]"""

import json, math, os, sys, copy, time, torch, torch.nn as nn, torch.nn.functional as F

try:
    import gpu_helpers  # memory cap on the shared host
except ImportError:
    pass
SMOKE = "--smoke" in sys.argv
dev = "cuda" if torch.cuda.is_available() else "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "smoke.jsonl" if SMOKE else "results.jsonl")
P, CAP, EVERY, DELTA = 59, (300 if SMOKE else 12000), 50, 1e-5
Q = lambda x: 0.5 * math.erfc(x / math.sqrt(2))
theta = lambda e, r: Q(e / r - r / 2) - math.exp(e) * Q(e / r + r / 2)


def eps_of(
    rho,
):  # Renyi -> (eps, delta), tight conversion, order multiplied in (the released code forgets it)
    a = torch.logspace(-4, 5, 400000, dtype=torch.float64) + 1
    return (a * rho + torch.log((a - 1) / a) - (math.log(DELTA) + torch.log(a)) / (a - 1)).min().item()


def bis(f, lo, hi):
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) < 0 else (lo, m)
    return lo


RHO1 = bis(lambda r: eps_of(r) - 1, 1e-4, 1)
T = 10
R_MC = bis(lambda r: theta(1.0, r) ** T - DELTA, 0.05, 5)
A = torch.arange(P * P, device=dev)
a_, b_ = A // P, A % P
Y = dict(add=(a_ + b_) % P, mul=(a_ * b_) % P, sq=(a_ * a_ + b_ * b_) % P)


class Net(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.ea, s.eb, s.l1, s.l2 = nn.Embedding(P, d), nn.Embedding(P, d), nn.Linear(d, h), nn.Linear(h, P)
        [nn.init.normal_(e.weight, std=d**-0.5) for e in (s.ea, s.eb)]

    def forward(s, i):
        return s.l2(F.relu(s.l1(s.ea(a_[i]) + s.eb(b_[i]))))


SZ = dict(S=(64, 256), L=(512, 4096), XL=(1024, 16384))
vec = lambda m: torch.cat([p.detach().flatten() for p in m.parameters()])


def put(m, v):
    k = 0
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(v[k : k + p.numel()].view_as(p))
            k += p.numel()
    return m


clip = lambda v, C: v * min(1.0, C / max(v.norm().item(), 1e-12))
adam = lambda m: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1.0, betas=(0.9, 0.98))


def unit(op, size, sd):
    y = Y[op]
    g = torch.Generator().manual_seed(sd)
    q = torch.randperm(P * P, generator=g).to(dev)
    n = P * P // 2
    nf = n // 10
    fg, rt, te = q[:nf], q[nf:n], q[n:]
    al = q[:n]
    torch.manual_seed(sd)
    m0 = Net(*SZ[size]).to(dev)
    acc = lambda m, i: (m(i).argmax(1) == y[i]).float().mean().item()

    def grad(m, i):
        l = F.cross_entropy(m(i), y[i])
        return torch.cat([x.flatten() for x in torch.autograd.grad(l, list(m.parameters()))])

    def auc(m):
        with torch.no_grad():
            u, v = (F.cross_entropy(m(i).double(), y[i], reduction="none") for i in (fg, te))
        return ((u[:, None] < v[None]).double() + 0.5 * (u[:, None] == v[None]).double()).mean().item()

    def learn(m, idx):
        o = adam(m)
        first = None
        t = 0
        while t < CAP and first is None:
            for _ in range(EVERY):
                o.zero_grad()
                F.cross_entropy(m(idx), y[idx]).backward()
                o.step()
                t += 1
            with torch.no_grad():
                first = t if acc(m, te) > 0.99 else None
        for _ in range(500 if not SMOKE else 50):
            o.zero_grad()
            F.cross_entropy(m(idx), y[idx]).backward()
            o.step()
        with torch.no_grad():
            return dict(
                steps=first or CAP, reached=first is not None, auc=auc(m), te=acc(m, te), fg=acc(m, fg)
            )

    base = dict(op=op, size=size, seed=sd)
    rows = []
    D = copy.deepcopy(m0)
    r = learn(D, al)
    rows.append(dict(base, m="D", **r))
    wD = vec(D)
    p = len(wD)
    r = learn(copy.deepcopy(m0), rt)
    rows.append(dict(base, m="retrain", **r))
    torch.manual_seed(1000 + sd)
    wU = vec(Net(*SZ[size])).to(dev)
    torch.manual_seed(2000 + sd)
    s = vec(Net(*SZ[size])).pow(2).mean().sqrt().item()  # s: a public constant (size of another fresh start)
    arms = [("eps1", s * math.sqrt(2 * RHO1) / 4), ("released", s * math.sqrt(2.0) / 4)] + [
        ("R%g" % R, R * s * math.sqrt(p)) for R in ((0.03, 0.1, 0.3, 1.0, 3.0) if not SMOKE else (1.0,))
    ]
    gam = 1e-2
    for nm, C0 in arms:
        rho = (4 * C0) ** 2 / (2 * s * s)
        C1 = C0 / (gam * T)
        for st, w in (("D", wD), ("U", wU)):
            G = torch.Generator(dev).manual_seed(77 + sd)
            x = clip(w, C0)
            m = copy.deepcopy(m0)
            for _ in range(T):
                x = (
                    x
                    - gam * clip(grad(put(m, x), rt), C1)
                    + s / math.sqrt(T) * torch.randn(p, device=dev, generator=G)
                )
            put(m, x)
            a0 = acc(m, te)
            rows.append(
                dict(
                    base,
                    m="GC",
                    arm=nm,
                    start=st,
                    C0=C0,
                    R=C0 / (s * math.sqrt(p)),
                    eps=eps_of(rho),
                    acc0=a0,
                    norm_ratio=(w.norm() / (s * math.sqrt(p))).item(),
                    **learn(m, rt)
                )
            )
    C2 = R_MC * s / 2
    for st, w in (("D", wD), ("U", wU)):
        G = torch.Generator(dev).manual_seed(78 + sd)
        x = w.clone()
        m = copy.deepcopy(m0)
        for _ in range(T):
            x = clip(x - gam * grad(put(m, x), rt), C2) + s * torch.randn(p, device=dev, generator=G)
        rows.append(dict(base, m="MC", arm="eps1", start=st, C2=C2, eps=1.0, **learn(put(m, x), rt)))
    return rows


if __name__ == "__main__":
    print(
        "device",
        dev,
        torch.cuda.get_device_name(0) if dev == "cuda" else "",
        "rho for eps=1: %.4f, eps at rho=1: %.2f, MC ratio %.3f" % (RHO1, eps_of(1.0), R_MC),
        flush=True,
    )
    done = (
        {(r["op"], r["size"], r["seed"]) for r in map(json.loads, open(OUT))}
        if os.path.exists(OUT)
        else set()
    )
    J = (
        [(o, "S", s) for s in range(5) for o in ("add", "mul", "sq")]
        + [("add", "L", s) for s in range(5)]
        + [("add", "XL", s) for s in range(5)]
    )
    for j in (J[:1] if SMOKE else J):
        if j in done:
            continue
        t = time.time()
        rows = unit(*j)
        with open(OUT, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))
        print(
            j,
            "%.0fs" % (time.time() - t),
            " ".join(
                "%s%s%s:%s"
                % (
                    r["m"],
                    "/" + r["arm"] if "arm" in r else "",
                    "/" + r["start"] if "start" in r else "",
                    r["steps"] if r["reached"] else "cap",
                )
                for r in rows
            ),
            flush=True,
        )
    print("ALLDONE", flush=True)
