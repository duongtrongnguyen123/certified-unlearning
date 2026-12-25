import os, json, glob, pickle, math, time, traceback, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.use_deterministic_algorithms(True, warn_only=True)
dev = "cuda"
d = os.path.dirname(
    [p for p in glob.glob("/kaggle/input/**/data_batch_1", recursive=True) if os.path.isfile(p)][0]
)
g = lambda f: pickle.load(open(f"{d}/{f}", "rb"), encoding="latin1")
B = [g(f"data_batch_{i}") for i in range(1, 6)]
te = g("test_batch")
X = torch.tensor(np.concatenate([b["data"] for b in B])).view(-1, 3, 32, 32).float().to(dev) / 255
Y = torch.tensor(sum([list(b["labels"]) for b in B], [])).to(dev)
XT = torch.tensor(np.array(te["data"])).view(-1, 3, 32, 32).float().to(dev) / 255
YT = torch.tensor(te["labels"]).to(dev)
mu, sd = X.mean((0, 2, 3), keepdim=True), X.std((0, 2, 3), keepdim=True)
X, XT = (X - mu) / sd, (XT - mu) / sd


def net(a):
    if a[:4] == "mlpw":
        w = int(a[4:])
        return nn.Sequential(
            nn.Flatten(), nn.Linear(3072, w), nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 10)
        )
    if a == "linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(3072, 10))
    if a == "mlp":
        return nn.Sequential(
            nn.Flatten(), nn.Linear(3072, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 10)
        )
    w = int(a[3:])
    c = lambda i, o, s: [nn.Conv2d(i, o, 3, s, 1), nn.GroupNorm(8, o), nn.ReLU()]
    return nn.Sequential(
        *c(3, w, 1),
        *c(w, w, 2),
        *c(w, 2 * w, 1),
        *c(2 * w, 2 * w, 2),
        *c(2 * w, 4 * w, 1),
        *c(4 * w, 4 * w, 2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4 * w, 10),
    )


LRS = lambda a: 0.02 if a[:3] == "mlp" else 0.05
LR = dict(linear=1e-3, mlp=0.02, cnn16=0.05, cnn64=0.05, cnn192=0.05)
vec = lambda m: torch.cat([p.detach().reshape(-1) for p in m.parameters()])


def setv(m, v):
    i = 0
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(v[i : i + p.numel()].view_as(p))
            i += p.numel()


@torch.no_grad()
def out(m):
    m.eval()
    z = torch.cat([m(XT[i : i + 1000]) for i in range(0, 10000, 1000)])
    m.train()
    return z.argmax(1)


def train(m, idx, ep, lr, seed, snaps=()):
    n = len(idx)
    opt = torch.optim.SGD(m.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    g = torch.Generator().manual_seed(seed)
    T = ep * n // 100
    t = 0
    S = {}
    if 0 in snaps:
        S[0] = vec(m)
    for _ in range(ep):
        o = torch.randperm(n, generator=g)
        for k in range(0, n, 100):
            for q in opt.param_groups:
                q["lr"] = lr * 0.5 * (1 + math.cos(math.pi * t / T))
            b = idx[o[k : k + 100]].to(dev)
            opt.zero_grad()
            F.cross_entropy(m(X[b]), Y[b]).backward()
            opt.step()
            t += 1
            if t in snaps:
                S[t] = vec(m)
    return S


def job(a, seed, n, lrf, pre, emit):
    r = torch.Generator().manual_seed(1000 + seed)
    P0 = torch.randperm(50000, generator=r)
    P, PUB = P0[:n], P0[25000:]
    rep = torch.randint(n // 10, n, (n // 10,), generator=r)
    EPS = 20
    T = EPS * n // 100
    snaps = [t for t in (1, 3, 10, 30, 100, 300, 1000, 2000, 4000, 10000) if t < T] + [T]
    ref = None
    lr = LRS(a) * lrf
    torch.manual_seed(seed)
    base = net(a).to(dev)
    if pre:
        train(base, PUB, 20, LRS(a), 9000 + seed)
    wb = vec(base)
    emit(
        dict(
            a=a,
            seed=seed,
            n=n,
            lrf=lrf,
            pre=pre,
            m="start",
            p=len(wb),
            acc=(out(base) == YT).float().mean().item(),
        )
    )

    def fresh():
        m = net(a).to(dev)
        setv(m, wb)
        return m

    m = fresh()
    w0 = vec(m)
    p = len(w0)
    for nm, k, sh in (
        ("D", 0, 0),
        ("rerun", 0, 0),
        ("del1", 1, 0),
        ("del10pct", n // 10, 0),
        ("order", 0, 5000),
    ):
        idx = P.clone()
        idx[:k] = P[rep[:k]]
        m = fresh()
        S = train(m, idx, EPS, lr, seed + sh, snaps)
        o = out(m)
        if ref is None:
            ref, oD = S, o
        emit(
            dict(
                a=a,
                seed=seed,
                n=n,
                lrf=lrf,
                pre=pre,
                p=p,
                m=nm,
                k=k,
                steps=snaps,
                w0=w0.norm().item(),
                d=[(S[t] - ref[t]).norm().item() for t in snaps],
                M=[(S[t] - w0).norm().item() for t in snaps],
                acc=(o == YT).float().mean().item(),
                disagree=(o != oD).float().mean().item(),
            )
        )
    M = (ref[T] - w0).norm().item()
    keep = P[n // 10 :]
    m = fresh()
    train(m, keep, 1, lr / 2, seed + 1)
    emit(
        dict(
            a=a, seed=seed, n=n, lrf=lrf, pre=pre, p=p, m="fresh1ep", acc=(out(m) == YT).float().mean().item()
        )
    )
    for k in (1, 3, 10):
        for nm, s in (("old", ref[T]), ("init", w0)):
            gg = torch.Generator(dev).manual_seed(77 + seed)
            setv(m, s + k * M / math.sqrt(p) * torch.randn(p, device=dev, generator=gg))
            a0 = (out(m) == YT).float().mean().item()
            train(m, keep, 1, lr / 2, seed + 1)
            emit(
                dict(
                    a=a,
                    seed=seed,
                    n=n,
                    lrf=lrf,
                    pre=pre,
                    p=p,
                    m="noise",
                    start=nm,
                    k=k,
                    acc0=a0,
                    acc=(out(m) == YT).float().mean().item(),
                )
            )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r3_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for j in json.loads(os.environ["CFG"]):
        t = time.time()
        try:
            job(*j, emit)
            print(j, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1000:], job=j))
            print(traceback.format_exc(), flush=True)
