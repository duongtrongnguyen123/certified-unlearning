import os, json, glob, csv, math, time, re, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

dev = "cuda"
csv.field_size_limit(10**9)
RHO = 0.0306


def eps_of(rho, delta=1e-5):
    return min(q * rho + math.log(1 / delta) / (q - 1) for q in [1 + 0.05 * i for i in range(1, 4000)])


f = [p for p in glob.glob("/kaggle/input/**/*.csv", recursive=True) if "imdb" in p.lower()][0]
R = list(csv.DictReader(open(f, encoding="utf-8")))
TX = [re.sub("<br */?>", " ", r["review"]) for r in R]
Y = torch.tensor([1.0 if r["sentiment"] == "positive" else -1.0 for r in R], dtype=torch.float64, device=dev)


def feats(size):
    c = [
        p
        for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if f"/{size}b" in p.lower() and "qwen2.5" in p.lower()
    ]
    p = os.path.dirname(sorted(c)[0])
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float16).to(dev).model.eval()
    tok.padding_side = "right"
    tok.pad_token = tok.pad_token or tok.eos_token
    o = sorted(range(NX), key=lambda i: len(TX[i]))
    Z = None
    with torch.no_grad():
        for k in range(0, NX, 32):
            b = o[k : k + 32]
            e = tok(
                [TX[i] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=256
            ).to(dev)
            h = m(**e).last_hidden_state.double()
            a = e["attention_mask"][..., None]
            v = (h * a).sum(1) / a.sum(1)
            if Z is None:
                Z = torch.zeros(NX, v.shape[1], dtype=torch.float64, device=dev)
            Z[torch.tensor(b, device=dev)] = v
    return Z


NX = 40000


def grad(w, X, y, lam):
    s = -torch.sigmoid(-y * (X @ w)) * y
    return X.T @ s / len(y) + lam * w


def hess(w, X, y, lam):
    q = torch.sigmoid(X @ w)
    return (X.T * (q * (1 - q))) @ X / len(y) + lam * torch.eye(X.shape[1], dtype=X.dtype, device=dev)


def obj(w, X, y, lam):
    return F.softplus(-y * (X @ w)).mean() + lam / 2 * w @ w


def solve(X, y, lam, w=None):
    w = torch.zeros(X.shape[1], dtype=X.dtype, device=dev) if w is None else w.clone()
    n = 0
    for _ in range(100):
        g = grad(w, X, y, lam)
        if g.norm() < 1e-11:
            break
        s = torch.linalg.solve(hess(w, X, y, lam), g)
        t = 1.0
        o = obj(w, X, y, lam)
        while obj(w - t * s, X, y, lam) > o + 1e-14 and t > 1e-6:
            t /= 2
        w = w - t * s
        n += 1
    return w, n


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r5_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size in json.loads(os.environ["CFG"]):
        t0 = time.time()
        Z = feats(size)
        torch.cuda.empty_cache()
        print(size, Z.shape, "features %.0fs" % (time.time() - t0), flush=True)
        for rep in range(3):
            pm = torch.randperm(NX, generator=torch.Generator().manual_seed(rep))
            tr, tst = pm[:20000], pm[20000:]
            mu, sd = (
                Z[tst[10000:]].mean(0),
                Z[tst[10000:]].std(0) + 1e-9,
            )  # scaling from 10000 reviews treated as public
            pub = (Z[tst[10000:]] - mu) / sd
            X = (Z - mu) / sd
            X = X / X.norm(dim=1, keepdim=True)
            XT, YT = X[tst[:10000]], Y[tst[:10000]]
            Xd, Yd = X[tr], Y[tr]
            n, p = Xd.shape
            acc = lambda w: ((XT @ w) * YT > 0).double().mean().item()

            def noisy(w, s, k=20):
                g = torch.Generator(dev).manual_seed(rep)
                W = w[:, None] + s * torch.randn(p, k, dtype=torch.float64, device=dev, generator=g)
                return (((XT @ W) * YT[:, None]) > 0).double().mean().item(), W[:, 0]

            def auc(w, F_):
                a = F.softplus(-Yd[F_] * (Xd[F_] @ w))
                b = F.softplus(-YT * (XT @ w))
                return (
                    (a[:, None] < b[None]).double().mean() + 0.5 * (a[:, None] == b[None]).double().mean()
                ).item()

            words = {}
            for wd in ("horror", "musical", "zombie", "war"):
                words[wd] = torch.tensor(
                    [i for i, j in enumerate(tr.tolist()) if re.search(rf"\b{wd}s?\b", TX[j], re.I)],
                    device=dev,
                )
            for lam in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
                w, it = solve(Xd, Yd, lam)
                emit(
                    dict(
                        size=size,
                        p=p,
                        rep=rep,
                        lam=lam,
                        m="D",
                        acc=acc(w),
                        norm=w.norm().item(),
                        newton=it,
                        clip=noisy(w, 2 * w.norm().item() / math.sqrt(2 * RHO))[0],
                    )
                )
                for nm, F_ in [
                    (f"rand{k}", torch.arange(k, device=dev)) for k in (1, 10, 100, 1000, 2000)
                ] + [("w_" + a, b) for a, b in words.items()]:
                    kp = torch.ones(n, dtype=torch.bool, device=dev)
                    kp[F_] = False
                    XK, YK = Xd[kp], Yd[kp]
                    wr, itr = solve(XK, YK, lam)
                    g = grad(w, XK, YK, lam)
                    b0 = g.norm().item() / lam
                    w1 = w - torch.linalg.solve(hess(w, XK, YK, lam), g)
                    b1 = grad(w1, XK, YK, lam).norm().item() / lam
                    s0, s1 = b0 / math.sqrt(2 * RHO), b1 / math.sqrt(2 * RHO)
                    n0, W0 = noisy(w, s0)
                    n1, W1 = noisy(w1, s1)
                    emit(
                        dict(
                            size=size,
                            p=p,
                            rep=rep,
                            lam=lam,
                            m=nm,
                            k=len(F_),
                            acc_D=acc(w),
                            acc_R=acc(wr),
                            newton_R=itr,
                            d=(w - wr).norm().item(),
                            M=w.norm().item(),
                            b0=b0,
                            d1=(w1 - wr).norm().item(),
                            b1=b1,
                            acc_n0=n0,
                            acc_n1=n1,
                            auc_D=auc(w, F_),
                            auc_R=auc(wr, F_),
                            auc_n0=auc(W0, F_),
                            auc_n1=auc(W1, F_),
                            agree=((XT @ w1 > 0) == (XT @ wr > 0)).double().mean().item(),
                        )
                    )
            print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
        del Z, X, Xd, XT
        torch.cuda.empty_cache()
