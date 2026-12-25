import os, sys, json, math, time, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r5_head import *

fo = open(f"{os.environ['OUT']}/r8s_{os.environ['WID']}.jsonl", "a")
emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())


def sqrtm(H, e):
    v, U = torch.linalg.eigh(H)
    return (U * v.clamp(min=1e-300) ** e) @ U.T


for size in json.loads(os.environ["CFG"]):
    t0 = time.time()
    Z = feats(size)
    for rep in range(3):
        pm = torch.randperm(NX, generator=torch.Generator().manual_seed(rep))
        tst = pm[20000:]
        mu, sd = Z[tst[10000:]].mean(0), Z[tst[10000:]].std(0) + 1e-9
        X = (Z - mu) / sd
        X = X / X.norm(dim=1, keepdim=True)
        XT, YT = X[tst[:10000]], Y[tst[:10000]]
        p = X.shape[1]
        acc = lambda w: ((XT @ w) * YT > 0).double().mean().item()
        gn = torch.Generator(dev).manual_seed(rep)
        E = torch.randn(p, 20, dtype=torch.float64, device=dev, generator=gn)

        def na(w, S):
            return (((XT @ (w[:, None] + S)) * YT[:, None]) > 0).double().mean().item()

        for n in (300, 1000, 20000):
            Xd, Yd = X[pm[:n]], Y[pm[:n]]
            for lam in (1e-6, 1e-5, 1e-4, 1e-3):
                w, _ = solve(Xd, Yd, lam)
                for k in sorted({max(1, n // 100), n // 20, n // 10}):
                    try:
                        XK, YK = Xd[k:], Yd[k:]
                        nK = n - k
                        wr, _ = solve(XK, YK, lam)
                        w1 = w.clone()
                        H0 = XK.T @ XK / (4 * nK) + lam * torch.eye(p, dtype=X.dtype, device=dev)
                        H0r, H0i = sqrtm(H0, 0.5), sqrtm(H0, -0.5)
                        for st in range(0, 3):
                            if st:
                                w1 = w1 - torch.linalg.solve(hess(w1, XK, YK, lam), grad(w1, XK, YK, lam))
                            g1 = grad(w1, XK, YK, lam)
                            H1 = hess(w1, XK, YK, lam)
                            b = g1.norm().item() / lam
                            Hi = sqrtm(H1, -0.5)
                            lm = torch.linalg.eigvalsh(Hi @ H0 @ Hi)[-1].item()
                            q = (g1 @ torch.linalg.solve(H1, g1)).item()
                            d0b = math.exp(min(b, 300)) * math.sqrt(lm * max(q, 0))
                            d0b = min(d0b, math.sqrt(torch.linalg.eigvalsh(H0)[-1].item()) * b)
                            dt = w1 - wr
                            d0 = (H0r @ dt).norm().item()
                            c = 1 / math.sqrt(2 * RHO)
                            emit(
                                dict(
                                    size=size,
                                    p=p,
                                    rep=rep,
                                    n=n,
                                    lam=lam,
                                    k=k,
                                    steps=st,
                                    acc_D=acc(w),
                                    acc_R=acc(wr),
                                    b=b,
                                    d=dt.norm().item(),
                                    d0b=d0b,
                                    d0=d0,
                                    lmax=lm,
                                    iso=na(w1, b * c * E),
                                    shaped=na(w1, d0b * c * (H0i @ E)),
                                    iso_true=na(w1, dt.norm().item() * c * E),
                                    shaped_true=na(w1, d0 * c * (H0i @ E)),
                                    agree=((XT @ w1 > 0) == (XT @ wr > 0)).double().mean().item(),
                                )
                            )
                    except Exception:
                        emit(dict(error=traceback.format_exc()[-600:], job=[size, rep, n, lam, k]))
        print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
    del Z, X
    torch.cuda.empty_cache()
