"""design/arithmetic_hard.md, units [kind, name, seed] from env CFG"""

import os, sys, json, time, copy, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import *

SM = bool(os.environ.get("SMOKE"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = open(os.path.join(os.environ.get("OUT", "."), "ar2_%s.jsonl" % os.environ.get("WID", "0")), "a")
emit = lambda **r: (OUT.write(json.dumps(r) + "\n"), OUT.flush())
S = dict(
    s5=("s5", 0.5, 128, 512, 1, 1e-3, 3.0, 0.99),
    s5big=("s5", 0.5, 512, 4096, 1, 1e-3, 3.0, 0.99),
    cond=("cond_59", 0.7, 256, 1024, 2, 1e-3, 3.0, 0.96),
    abc=("abc_17", 0.7, 256, 1024, 2, 1e-3, 1.0, 0.99),
    rand=("rand", 0.5, 128, 512, 1, 1e-3, 3.0, None),
    rsym=("rsym", 0.7, 128, 512, 1, 1e-3, 3.0, None),
    poly=("poly_59", 0.85, 128, 512, 1, 3e-3, 3.0, None),
)
FIXED = 6000
CAP = 45000
if SM:
    CAP, FIXED = 300, 300


def data(nm):
    if nm == "rsym":
        X, Y, V, C = table("rand", dev)
        T = Y.view(120, 120)
        T = torch.triu(T) + torch.triu(T, 1).T
        return X, T.flatten(), V, C
    return table(nm, dev)


def opt(m, lr, wd):
    return torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))


def steps(m, o, X, Y, n):
    for _ in range(n):
        o.zero_grad(set_to_none=True)
        F.cross_entropy(m(X), Y).backward()
        o.step()


@torch.no_grad()
def nll(m, X, Y):
    return torch.cat(
        [
            F.cross_entropy(m(X[i : i + 8192]).double(), Y[i : i + 8192], reduction="none")
            for i in range(0, len(Y), 8192)
        ]
    )


@torch.no_grad()
def acc(m, X, Y):
    return (
        torch.cat([m(X[i : i + 8192]).argmax(1) == Y[i : i + 8192] for i in range(0, len(Y), 8192)])
        .float()
        .mean()
        .item()
        if len(Y)
        else None
    )


def auc(a, b):
    return ((a[:, None] < b[None]).double().mean() + 0.5 * (a[:, None] == b[None]).double().mean()).item()


def learn(m, lr, wd, X, Y, Xt, Yt, thr):
    o = opt(m, lr, wd)
    t = 0
    if thr is None:
        z = FIXED * (2 if len(m.e) == 2 and m.o.out_features == 120 else 1)
        steps(m, o, X, Y, z)
        return z, True
    while t < CAP:
        steps(m, o, X, Y, 100)
        t += 100
        if acc(m, Xt[:3000], Yt[:3000]) > thr:
            steps(m, o, X, Y, 500 if not SM else 10)
            return t + 500, True
    return CAP, False


def kindA(name, sd):
    nm, fr, d, h, L, lr, wd, thr = S[name]
    X, Y, V, C = data(nm)
    n = len(Y)
    q = torch.randperm(n, generator=torch.Generator().manual_seed(sd)).to(dev)
    k = int(fr * n)
    al, te = q[:k], q[k:]
    mirror = name in ("rsym", "poly")
    G = {}
    if (
        mirror
    ):  # forgotten: ordered questions with a != b; half have their mirror kept, half lose both directions
        P = V
        tr = torch.zeros(n, dtype=torch.bool, device=dev)
        tr[al] = True
        mir = X[al][:, 1] * P + X[al][:, 0]
        both = al[tr[mir] & (X[al][:, 0] < X[al][:, 1])]
        u = len(al) // 30
        keep, gone = both[:u], both[u : u + u // 2 + 1]
        G = dict(kept=keep, gone=torch.cat([gone, X[gone][:, 1] * P + X[gone][:, 0]]))
        fg = torch.cat(list(G.values()))
        f_ = torch.zeros(n, dtype=torch.bool, device=dev)
        f_[fg] = True
        rt = al[~f_[al]]
        mt = X[te][:, 1] * P + X[te][:, 0]
        tv = te[~tr[mt]]
        tm = te[tr[mt] & ~f_[mt]]
    else:
        fg, rt = al[: k // 10], al[k // 10 :]
    torch.manual_seed(sd)
    m0 = Net(X.shape[1], V, C, d, h, L).to(dev)
    xt, yt = X[te], Y[te]
    base = dict(
        kind="A", task=name, seed=sd, params=sum(p.numel() for p in m0.parameters()), nf=len(fg), ntrain=k
    )

    def rep(m, arm, **kw):
        lf, lt = nll(m, X[fg], Y[fg]), nll(m, xt, yt)
        r = dict(
            base,
            arm=arm,
            auc=auc(lf, lt),
            fg=acc(m, X[fg], Y[fg]),
            te=acc(m, xt, yt),
            rt=acc(m, X[rt], Y[rt]),
            **kw
        )
        if mirror:
            r.update(
                {"fg_" + g: acc(m, X[i], Y[i]) for g, i in G.items()},
                te_mirror_taught=acc(m, X[tm], Y[tm]),
                te_mirror_not=acc(m, X[tv], Y[tv]),
            )
        emit(**r)

    D = copy.deepcopy(m0)
    s1, ok1 = learn(D, lr, wd, X[al], Y[al], xt, yt, thr)
    rep(D, "D", steps=s1, ok=ok1)
    R = copy.deepcopy(m0)
    s2, ok2 = learn(R, lr, wd, X[rt], Y[rt], xt, yt, thr)
    rep(R, "R", steps=s2, ok=ok2)
    m = copy.deepcopy(D)
    o = opt(m, lr, wd)
    t = 0
    for sh in (0.02, 0.05, 0.1, 0.25, 0.5):
        z = max(1, int(sh * s2))
        steps(m, o, X[rt], Y[rt], z - t)
        t = z
        rep(m, "ft%g" % sh, steps=t)
    m = copy.deepcopy(D)
    o = opt(m, lr / 3, wd)
    W = Y.clone()
    W[fg] = (
        Y[fg] + torch.randint(1, C, (len(fg),), device=dev, generator=torch.Generator(dev).manual_seed(sd))
    ) % C
    steps(m, o, X[al], W[al], max(1, int(0.05 * s2)))
    rep(m, "wrong0.05")


def kindC(name, sd):
    nm, fr, d, h, L, lr, wd, thr = S[name]
    X, Y, V, C = data(nm)
    n = len(Y)
    q = torch.randperm(n, generator=torch.Generator().manual_seed(sd)).to(dev)
    k = int(fr * n)
    al, te = q[:k], q[k:]
    fg, rt = al[: k // 10], al[k // 10 :]
    torch.manual_seed(sd)
    D = Net(X.shape[1], V, C, d, h, L).to(dev)
    s1, ok = learn(D, lr, wd, X[al], Y[al], X[te], Y[te], thr)
    a = lambda m: auc(nll(m, X[fg], Y[fg]), nll(m, X[te], Y[te]))
    emit(kind="C", task=name, seed=sd, lr=0, wd=0, t=0, u=0, auc=a(D), te=acc(D, X[te], Y[te]), ok=ok)
    for l2 in (1e-3, 3e-3):
        for w2 in (0.3, 1.0, 3.0):
            m = copy.deepcopy(D)
            o = opt(m, l2, w2)
            t = 0
            for z in sorted(
                {max(1, round(u / (l2 * w2))) for u in (0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 3.0)}
                | {50, 100, 200, 400, 1000}
            ):
                if SM and z > 200:
                    break
                steps(m, o, X[rt], Y[rt], z - t)
                t = z
                emit(
                    kind="C",
                    task=name,
                    seed=sd,
                    lr=l2,
                    wd=w2,
                    t=t,
                    u=l2 * w2 * t,
                    auc=a(m),
                    te=acc(m, X[te], Y[te]),
                )


def kindD(name, sd):
    nm, fr, d, h, L, lr, wd, thr = S[name]
    X, Y, V, C = data(nm)
    n = len(Y)
    g = torch.Generator().manual_seed(sd)
    rows = torch.randperm(120, generator=g)[:6].to(dev)
    inr = (X[:, 0][:, None] == rows[None]).any(1)
    q = torch.randperm(n, generator=g).to(dev)
    taught = torch.zeros(n, dtype=torch.bool, device=dev)
    taught[q[: n // 2]] = True
    base_, te_ = q[taught[q] & ~inr[q]], q[~taught[q] & ~inr[q]]
    TR, TE = [], []
    for r in rows:
        z = q[X[q][:, 0] == r]
        TR.append(z[:60])
        TE.append(z[60:])
    TE = torch.cat(TE)
    torch.manual_seed(sd)
    m0 = Net(2, V, C, d, h, L).to(dev)
    full = torch.cat([base_] + TR)
    D = copy.deepcopy(m0)
    s1, ok = learn(D, lr, wd, X[full], Y[full], X[te_], Y[te_], thr)
    emit(
        kind="D",
        task=name,
        seed=sd,
        arm="D",
        k=60,
        row=acc(D, X[TE], Y[TE]),
        other=acc(D, X[te_], Y[te_]),
        steps=s1,
        ok=ok,
    )
    for k in (0, 1, 2, 3, 5, 10, 20, 40):
        keep = torch.cat([base_] + [z[:k] for z in TR])
        fg = torch.cat([z[k:] for z in TR])
        R = copy.deepcopy(m0)
        s2, ok = learn(R, lr, wd, X[keep], Y[keep], X[te_], Y[te_], thr)
        e = lambda m, arm, **kw: emit(
            kind="D",
            task=name,
            seed=sd,
            arm=arm,
            k=k,
            row=acc(m, X[TE], Y[TE]),
            forgot=acc(m, X[fg], Y[fg]),
            other=acc(m, X[te_], Y[te_]),
            **kw
        )
        e(R, "R", steps=s2, ok=ok)
        m = copy.deepcopy(D)
        steps(m, opt(m, lr, wd), X[keep], Y[keep], int(0.1 * s2))
        e(m, "ft0.1")
        m = copy.deepcopy(D)
        W = Y.clone()
        W[fg] = (
            Y[fg]
            + torch.randint(1, C, (len(fg),), device=dev, generator=torch.Generator(dev).manual_seed(sd))
        ) % C
        i = torch.cat([keep, fg])
        steps(m, opt(m, lr / 3, wd), X[i], W[i], int(0.05 * s2))
        e(m, "wrong0.05")


if __name__ == "__main__":
    for kd, name, sd in json.loads(os.environ["CFG"]):
        t = time.time()
        try:
            dict(A=kindA, C=kindC, D=kindD)[kd](name, sd)
            print(kd, name, sd, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(kind="error", job=[kd, name, sd], err=traceback.format_exc()[-900:])
            print(traceback.format_exc(), flush=True)
