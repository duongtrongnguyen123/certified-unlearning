import os, sys, json, math, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convex_head_imdb import *

fo = open(f"{os.environ['OUT']}/r12_{os.environ['WID']}.jsonl", "a")
emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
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
        Xd, Yd = X[pm[:20000]], Y[pm[:20000]]
        acc = lambda w: ((XT @ w) * YT > 0).double().mean().item()
        E = torch.randn(
            p, 20, dtype=torch.float64, device=dev, generator=torch.Generator(dev).manual_seed(rep)
        )
        na = lambda w, s: (((XT @ (w[:, None] + s * E)) * YT[:, None]) > 0).double().mean().item()
        for lam in (1e-5, 1e-4, 1e-3):
            w0, _ = solve(Xd, Yd, lam)
            wr, _ = solve(Xd[2000:], Yd[2000:], lam)
            C0 = torch.linalg.cholesky(hess(w0, Xd, Yd, lam))
            for Tq in (1, 10, 100):
                for how in ("fresh1", "fixed1", "fixed3"):
                    try:
                        w = w0.clone()
                        B, A = [], []
                        t1 = time.time()
                        for t in range(Tq):
                            k = 2000 * (t + 1) // Tq
                            XK, YK = Xd[k:], Yd[k:]
                            if how == "fresh1":
                                w = w - torch.linalg.solve(hess(w, XK, YK, lam), grad(w, XK, YK, lam))
                            else:
                                for _ in range(int(how[-1])):
                                    w = w - torch.cholesky_solve(grad(w, XK, YK, lam)[:, None], C0)[:, 0]
                            b = grad(w, XK, YK, lam).norm().item() / lam
                            B.append(b)
                            if t in (0, Tq // 2, Tq - 1):
                                A.append(na(w, b / math.sqrt(2 * RHO / Tq)))
                        torch.cuda.synchronize()
                        emit(
                            dict(
                                size=size,
                                p=p,
                                rep=rep,
                                lam=lam,
                                T=Tq,
                                how=how,
                                acc_D=acc(w0),
                                acc_R=acc(wr),
                                acc_w=acc(w),
                                acc=A,
                                b_first=B[0],
                                b_last=B[-1],
                                b_max=max(B),
                                d=(w - wr).norm().item(),
                                secs=time.time() - t1,
                            )
                        )
                    except Exception:
                        emit(dict(error=traceback.format_exc()[-600:], job=[size, rep, lam, Tq, how]))
        print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
    del Z, X, Xd, XT
    torch.cuda.empty_cache()
