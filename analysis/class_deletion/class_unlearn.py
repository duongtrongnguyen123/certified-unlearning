"""design/class_deletion.md.  usage: class_unlearn.py gpu_index  (reads JOBS json from env: list of ["class", w, n, rep] or ["rand", w, N, rep])"""

import os, sys, json, glob, pickle, time, copy, traceback, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

dev = os.environ.get("DEV", "cuda")
SM = bool(os.environ.get("SMOKE"))
EP, EU, BS = (2, 1, 64) if SM else (20, 4, 256)
CLS = [1, 3, 5, 8, 9]
amp = dev == "cuda"
torch.backends.cudnn.benchmark = True


def load():
    if SM:
        r = np.random.RandomState(0)
        return (
            r.randint(0, 255, (3000, 3, 32, 32)).astype(np.uint8),
            np.arange(3000) % 10,
            r.randint(0, 255, (1000, 3, 32, 32)).astype(np.uint8),
            np.arange(1000) % 10,
        )
    d = os.path.dirname(
        [p for p in glob.glob("/kaggle/input/**/data_batch_1", recursive=True) if os.path.isfile(p)][0]
    )
    g = lambda f: pickle.load(open(f"{d}/{f}", "rb"), encoding="latin1")
    B = [g(f"data_batch_{i}") for i in range(1, 6)]
    t = g("test_batch")
    return (
        np.concatenate([b["data"] for b in B]).reshape(-1, 3, 32, 32),
        np.concatenate([b["labels"] for b in B]),
        t["data"].reshape(-1, 3, 32, 32),
        np.array(t["labels"]),
    )


X, Y, Xt, Yt = load()
mu, sdv = [
    torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((0.4914, 0.4822, 0.4465), (0.247, 0.2435, 0.2616))
]
prep = lambda x: (torch.tensor(x, device=dev).float() / 255 - mu) / sdv
X, Xt, Y, Yt = prep(X), prep(Xt), torch.tensor(Y, device=dev).long(), torch.tensor(Yt, device=dev).long()
K = 100 if SM else None


class Blk(nn.Module):
    def __init__(s, i, o, st):
        super().__init__()
        s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False)
        s.b1 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        s.b2 = nn.BatchNorm2d(o)
        s.sc = (
            nn.Sequential()
            if st == 1 and i == o
            else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), nn.BatchNorm2d(o))
        )

    def forward(s, x):
        return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sc(x))


class Net(nn.Module):
    def __init__(s, w):
        super().__init__()
        s.c = nn.Conv2d(3, w, 3, 1, 1, bias=False)
        s.b = nn.BatchNorm2d(w)
        L, i = [], w
        for o, st in ((w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)):
            L += [Blk(i, o, st), Blk(o, o, 1)]
            i = o
        s.L = nn.Sequential(*L)
        s.fc = nn.Linear(i, 10)

    def feat(s, x):
        return s.L(F.relu(s.b(s.c(x)))).mean((2, 3))

    def forward(s, x):
        return s.fc(s.feat(x))


def new(w, seed):
    torch.manual_seed(seed)
    return Net(w).to(dev).to(memory_format=torch.channels_last)


def aug(x, g):
    n = len(x)
    x = F.pad(x, (4, 4, 4, 4))
    o = torch.randint(0, 9, (2, n), device=dev, generator=g)
    r = torch.arange(32, device=dev)
    fl = torch.rand(n, device=dev, generator=g) < 0.5
    c = torch.where(fl[:, None], 31 - r[None], r[None]) + o[1][:, None]
    return x[
        torch.arange(n, device=dev)[:, None, None, None],
        torch.arange(3, device=dev)[None, :, None, None],
        (r[None] + o[0][:, None])[:, None, :, None],
        c[:, None, None, :],
    ]


def train(net, idx, ep, lr, seed, y=None):
    y = Y if y is None else y
    g = torch.Generator(dev).manual_seed(seed)
    st = len(idx) // BS
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=ep * st, pct_start=0.25)
    sc = torch.cuda.amp.GradScaler(enabled=amp)
    net.train()
    for _ in range(ep):
        p = idx[torch.randperm(len(idx), device=dev, generator=g)]
        for k in range(st):
            i = p[k * BS : (k + 1) * BS]
            with torch.autocast(dev, torch.float16, enabled=amp):
                l = F.cross_entropy(
                    net(aug(X[i], g).contiguous(memory_format=torch.channels_last)).float(), y[i]
                )
            opt.zero_grad(set_to_none=True)
            sc.scale(l).backward()
            sc.step(opt)
            sc.update()
            sch.step()
    return net


@torch.no_grad()
def out(net, x):
    net.eval()
    f = []
    for q in x.split(1000):
        with torch.autocast(dev, torch.float16, enabled=amp):
            f.append(net.feat(q.contiguous(memory_format=torch.channels_last)).float())
    f = torch.cat(f)
    return f, net.fc(f)


def auc(a, b):
    s = torch.cat([a, b]).double()
    r = torch.empty_like(s).cpu()
    s = s.cpu()
    u, inv, n = torch.unique(s, return_inverse=True, return_counts=True)
    rk = (n.cumsum(0) - (n - 1) / 2)[inv]
    return (
        1 - ((rk[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))).item()
    )  # P(loss of seen < loss of unseen)


def certop(w, D, seed):
    n = new(w, seed)
    P = [(p, q) for (k, p), (_, q) in zip(n.named_parameters(), D.named_parameters()) if p.dim() > 1]
    s = torch.cat([p.flatten() for p, _ in P]).pow(2).mean().sqrt().item()
    C0 = s / (
        2 * 3.731
    )  # noise std = size of a fresh start (public); clip so that eps=1, delta=1e-5 holds exactly
    nr = torch.sqrt(sum(q.pow(2).sum() for _, q in P)).item()
    k = min(1, C0 / nr)
    g = torch.Generator(dev).manual_seed(77 + seed)
    with torch.no_grad():
        [p.copy_(q * k + s * torch.randn(q.shape, device=dev, generator=g)) for p, q in P]
    return n  # batch-norm parameters and statistics come from the fresh network, so they carry nothing


def certmulti(w, D, seed, ret, kind, T=10):
    """gc: rho = Delta^2/(2 s^2) = 0.0306 with Delta = 2(C0 + C1 gamma T), noise s/sqrt(T) per step.  mc: clip the model to C2 every step, noise s, theta(2 C2/s)^T <= delta.  Both eps = 1, delta = 1e-5."""
    n = new(w, seed)
    P = [p for p in n.parameters() if p.dim() > 1]
    Q = [q.detach() for q in D.parameters() if q.dim() > 1]
    s = torch.cat([p.flatten() for p in P]).pow(2).mean().sqrt().item()
    g = torch.Generator(dev).manual_seed(78 + seed)
    gam = 0.01
    nrm = lambda L: torch.sqrt(sum(x.pow(2).sum() for x in L)).item()
    C0 = s * (2 * 0.0305) ** 0.5 / 4
    C1, C2 = C0 / (gam * T), 1.489 * s / 2
    k = min(1, C0 / nrm(Q)) if kind == "gc" else 1.0
    with torch.no_grad():
        [p.copy_(q * k) for p, q in zip(P, Q)]
    n.train()
    for t in range(T):
        i = ret[torch.randint(0, len(ret), (BS,), device=dev, generator=g)]
        G = torch.autograd.grad(
            F.cross_entropy(n(X[i].contiguous(memory_format=torch.channels_last)), Y[i]), P
        )
        with torch.no_grad():
            if kind == "gc":
                c = min(1, C1 / max(nrm(G), 1e-12))
                [
                    p.add_(-gam * c * d_ + s / T**0.5 * torch.randn(p.shape, device=dev, generator=g))
                    for p, d_ in zip(P, G)
                ]
            else:
                [p.add_(-gam * d_) for p, d_ in zip(P, G)]
                c = min(1, C2 / nrm(P))
                [p.mul_(c).add_(s * torch.randn(p.shape, device=dev, generator=g)) for p in P]
    f = new(w, seed + 9000)
    [
        setattr(m1, "running_mean", m0.running_mean) or setattr(m1, "running_var", m0.running_var)
        for m0, m1 in zip(f.modules(), n.modules())
        if isinstance(m1, nn.BatchNorm2d)
    ]
    return n  # batch-norm scales/shifts were never trained here; statistics reset, they depend on the old weights


def job_multi(w, n, rep, emit):
    job_class(w, n, rep, emit, multi=True)


def job_class(w, n, rep, emit, multi=False):
    c = CLS[rep]
    rg = np.random.default_rng(rep)
    y = Y.cpu().numpy()
    per = [rg.permutation(np.where(y == k)[0]) for k in range(10)]
    no = 4500 if not SM else 200
    n_ = n if not SM else 150
    T = lambda a: torch.tensor(np.concatenate(a), device=dev)
    oth = [per[k][:no] for k in range(10) if k != c]
    yt = Yt.cpu().numpy()
    pr = np.concatenate([np.where(yt == k)[0][:50] for k in range(10)])
    ev = np.setdiff1d(np.arange(len(yt)), pr)
    pr, ev = (torch.tensor(v, device=dev) for v in (pr, ev))
    ic, io = Yt[ev] == c, Yt[ev] != c

    def rep_(net, nm, Rp=None, mask=False, **k):
        f, z = out(net, Xt[ev])
        fp, _ = out(net, Xt[pr])
        z = z.clone()
        raw = z.clone()
        if mask:
            z[:, c] = -1e9
        p = z.argmax(1)
        m_, s_ = fp.mean(0), fp.std(0) + 1e-6
        A = torch.cat([(fp - m_) / s_, torch.ones(len(fp), 1, device=dev)], 1).double()
        B = torch.cat([(f - m_) / s_, torch.ones(len(f), 1, device=dev)], 1).double()
        O = F.one_hot(Yt[pr], 10).double()
        KK = A @ A.T
        q = (
            (
                B
                @ (
                    A.T
                    @ torch.linalg.solve(
                        KK + 0.1 * KK.diag().mean() * torch.eye(len(A), device=dev).double(), O - 0.1
                    )
                )
            ).argmax(1)
            if dev != "mps"
            else p
        )
        d_ = fgt[:1000]
        ld = F.cross_entropy(out(net, X[d_])[1], Y[d_], reduction="none")
        lu = F.cross_entropy(raw[ic], Yt[ev][ic], reduction="none")
        H = lambda v: torch.bincount(v[ic], minlength=10).tolist()
        emit(
            dict(
                kind="class",
                w=w,
                n=n,
                rep=rep,
                c=c,
                f=fr,
                m=nm,
                left=len(cls) - len(fgt),
                params=sum(v.numel() for v in net.parameters()),
                rec=(p[ic] == c).float().mean().item(),
                fp=(p[io] == c).float().mean().item(),
                acc=(p[io] == Yt[ev][io]).float().mean().item(),
                prec=(q[ic] == c).float().mean().item(),
                pacc=(q[io] == Yt[ev][io]).float().mean().item(),
                mia=auc(ld, lu),
                hist=H(p),
                agree=None if Rp is None else (p[ic] == Rp).float().mean().item(),
                **k,
            )
        )
        return p[ic]

    cls = per[c][:n_]
    t0 = time.time()
    D = train(new(w, rep), T(oth + [cls]), EP, 0.1, rep)
    tD = time.time() - t0
    if multi:
        for fr in (0.9, 1.0):
            fgt = torch.tensor(cls[: int(round(fr * len(cls)))], device=dev)
            ret = T(oth + [cls[len(fgt) :]])
            for ep in ((4, 10, 20) if not SM else (1,)):
                for nm, mk in (
                    ("op", lambda: certop(w, D, 400 + rep)),
                    ("gc", lambda: certmulti(w, D, 400 + rep, ret, "gc")),
                    ("mc", lambda: certmulti(w, D, 400 + rep, ret, "mc")),
                    ("scratch", lambda: new(w, 400 + rep)),
                ):
                    rep_(train(mk(), ret, ep, 0.1, 300 + rep), f"{nm}@{ep}")
        return
    for fr in (1.0, 0.9, 0.5):
        fgt = torch.tensor(cls[: int(round(fr * len(cls)))], device=dev)
        ret = T(oth + [cls[len(fgt) :]])
        R = train(new(w, rep), ret, EP, 0.1, 100 + rep)
        Rp = rep_(R, "R")
        rep_(D, "D", Rp, secs=tD)
        rep_(D, "mask", Rp, mask=True)
        rep_(train(new(w, 50 + rep), ret, EP, 0.1, 200 + rep), "R2", Rp)
        rep_(train(copy.deepcopy(D), ret, EU, 0.01, 300 + rep), "ft_lo", Rp)
        rep_(train(copy.deepcopy(D), ret, EU, 0.1, 300 + rep), "ft_hi", Rp)
        yy = Y.clone()
        g = torch.Generator(dev).manual_seed(rep)
        yy[fgt] = (c + torch.randint(1, 10, (len(fgt),), device=dev, generator=g)) % 10
        rep_(train(copy.deepcopy(D), torch.cat([ret, fgt]), EU, 0.01, 300 + rep, yy), "rl", Rp)
        rep_(train(certop(w, D, 400 + rep), ret, EU, 0.1, 300 + rep), "op", Rp)
        rep_(train(new(w, 400 + rep), ret, EU, 0.1, 300 + rep), "scratch", Rp)


def job_rand(w, N, rep, emit, kind="rand"):
    E = EP if kind == "rand" or SM else round(EP * 40000 / N)  # rfix: same number of steps for every N
    rg = np.random.default_rng(900 + rep)
    p = rg.permutation(len(Y))
    nf, nu, N_ = (500, 2000, N) if not SM else (100, 300, 1000)
    un, fg, rest = (torch.tensor(v, device=dev) for v in (p[:nu], p[nu : nu + nf], p[nu + nf : nu + N_]))

    def rep_(net, nm, **k):
        L = lambda i: F.cross_entropy(out(net, X[i])[1], Y[i], reduction="none")
        a, b, r = L(fg), L(un), out(net, X[rest[:5000]])[1]
        emit(
            dict(
                kind=kind,
                w=w,
                N=N,
                rep=rep,
                m=nm,
                params=sum(v.numel() for v in net.parameters()),
                mia=auc(a, b),
                lf=a.mean().item(),
                lu=b.mean().item(),
                train_acc=(r.argmax(1) == Y[rest[:5000]]).float().mean().item(),
                acc=(out(net, Xt)[1].argmax(1) == Yt).float().mean().item(),
                **k,
            )
        )

    t0 = time.time()
    D = train(new(w, rep), torch.cat([fg, rest]), E, 0.1, rep)
    rep_(D, "D", secs=time.time() - t0)
    rep_(train(new(w, rep), rest, E, 0.1, 100 + rep), "R")
    rep_(train(copy.deepcopy(D), rest, EU, 0.01, 300 + rep), "ft_lo")
    rep_(train(copy.deepcopy(D), rest, EU, 0.1, 300 + rep), "ft_hi")


if __name__ == "__main__":
    me, k = int(sys.argv[1]), int(sys.argv[2])
    fo = open(f"{os.environ.get('OUT', '/kaggle/working')}/class_{me}.jsonl", "a")

    def emit(r):
        fo.write(json.dumps(r) + "\n")
        fo.flush()

    for J in json.loads(os.environ["JOBS"])[me::k]:
        if J[0] == "skip":
            continue
        t = time.time()
        try:
            (
                job_multi(*J[1:], emit)
                if J[0] == "multi"
                else job_class(*J[1:], emit) if J[0] == "class" else job_rand(*J[1:], emit, kind=J[0])
            )
            print(J, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(kind="error", job=J, err=traceback.format_exc()[-900:]))
            print(J, traceback.format_exc(), flush=True)
