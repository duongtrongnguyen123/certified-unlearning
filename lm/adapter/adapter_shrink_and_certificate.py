import os, sys, json, time, math, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
import lm_people as L
from forget_people_relatives import people, T, RA

GEN = [
    "The capital of France is Paris, and the river that runs through it is the Seine.",
    "Water boils at one hundred degrees Celsius at sea level.",
    "The sun rises in the east and sets in the west.",
    "In 1969 the first humans walked on the surface of the Moon.",
    "She opened the door, looked outside and saw that it was raining.",
    "A triangle has three sides and the sum of its angles is 180 degrees.",
    "Shakespeare wrote Hamlet, Macbeth and Romeo and Juliet.",
    "To make bread you need flour, water, yeast and a little salt.",
]
los = lambda m: [x for x in m.modules() if isinstance(x, Lo)]


def fit2(
    m, tok, pos, ep, lr, seed, uA=0.0, uB=0.0, drop=()
):  # uA, uB: total decay exponents; dropped examples leave their batch, order and schedule stay
    r = random.Random(seed)
    N = math.ceil(len(pos) / BS) * ep
    f = lambda t: lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
    S = sum(f(t) for t in range(N))
    X = los(m)
    opt = torch.optim.AdamW(
        [
            dict(params=[x.A for x in X], weight_decay=uA / S),
            dict(params=[x.B for x in X], weight_decay=uB / S),
        ],
        lr=lr,
    )
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    t = 0
    m.train()
    D = set(drop)
    for _ in range(ep):
        o = list(range(len(pos)))
        r.shuffle(o)
        for k in range(0, len(o), BS):
            for g in opt.param_groups:
                g["lr"] = f(t)
            t += 1
            b = [pos[i] for i in o[k : k + BS] if i not in D]
            if not b:
                continue
            l = nll(m, tok, *zip(*b))[0].sum() / BS
            sc.scale(l).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
            sc.step(opt)
            sc.update()
            opt.zero_grad(set_to_none=True)


@torch.no_grad()
def score(m, tok, Q):
    m.eval()
    g = greedy(m, tok, [q[0] for q in Q])
    PR, AN = [q[0] for q in Q for _ in range(10)], [" " + v for q in Q for v in V[q[1]]]
    l = (
        torch.cat([nll(m, tok, PR[k : k + 160], AN[k : k + 160])[1] for k in range(0, len(PR), 160)])
        .view(-1, 10)
        .nan_to_num(1e4, 1e4)
    )
    ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
    z = l.gather(1, ok[:, None])
    return dict(
        free=sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q),
        choice=(l.argmin(1) == ok).float().mean().item(),
        auc=(((z < l).float().sum(1) + 0.5 * ((z == l).float().sum(1) - 1)) / 9).mean().item(),
    )


def allscores(m, tok, fg, kp, new):
    q = lambda ps, at: [(TE[a][0].format(n=p["n"]), a, p[a]) for p in ps for a in at]
    with torch.no_grad():
        gen = (
            nll(
                m.eval(),
                tok,
                ["The" if False else s.split()[0] for s in GEN],
                [" " + " ".join(s.split()[1:]) for s in GEN],
            )[0]
            .mean()
            .item()
        )
    return dict(
        deleted=score(m, tok, q(fg, RA)),
        kept=score(m, tok, q(kp[:40], RA)),
        rule=score(m, tok, q(new[:50], ["guild"])),
        gen=gen,
    )


def r_decay(size, rk, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    e = lambda nm, **k: emit(
        dict(exp="decay", size=size, rk=rk, rep=rep, m=nm, **k, **allscores(m, tok, fg, kp, new))
    )
    reset(m, rep)
    e("base")
    fit2(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    e("D")
    reset(m, rep)
    fit2(m, tok, T(kp), EP, 2e-4, 100 + rep)
    e("R")
    reset(m, rep)
    fit2(m, tok, T(kp), EU, 1e-4, 300 + rep)
    e("fresh")
    for v in (0, 0.5, 1, 2, 3, 5):
        for how, a, b in (("AB", v / 2, v / 2), ("B", 0.0, v)):
            if v == 0 and how == "B":
                continue
            put(m, sD)
            fit2(m, tok, T(kp), EU, 1e-4, 300 + rep, a, b)
            e("ft", v=v, how=how)


def r_eps(size, rk, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    e = lambda nm, **k: emit(
        dict(exp="eps", size=size, rk=rk, rep=rep, m=nm, **k, **allscores(m, tok, fg, kp, new))
    )
    reset(m, rep)
    s0 = save(m)
    fit2(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    p = sum(x.numel() for x in s0)
    C = sum(((a - b) ** 2).sum() for a, b in zip(sD, s0)).sqrt().item()
    for nm, s in (("taught", sD), ("public", s0)):
        put(m, s)
        fit2(m, tok, T(kp), EU, 1e-4, 300 + rep)
        e(nm, R=None, p=p, C=C)
    for R in (0.03, 0.1, 0.3, 1, 3, 10):
        sg = C / (R * math.sqrt(p))
        for nm, s in (("taught", sD), ("public", s0)):
            g = torch.Generator(dev).manual_seed(900 + rep)
            put(m, [x + sg * torch.randn(x.shape, device=dev, generator=g) for x in s])
            fit2(m, tok, T(kp), EU, 1e-4, 300 + rep)
            e(nm, R=R, p=p, C=C, rho=2 * C * C / sg**2)


def r_dist(size, rk, rep, emit, tok, m):
    P, new = people(rep)
    pos = T(P)
    per = len(pos) // len(P)
    reset(m, rep)
    s0 = save(m)
    X = los(m)
    ref = None
    prod = lambda s, t: [(s[2 * i], s[2 * i + 1], t[2 * i], t[2 * i + 1]) for i in range(len(X))]

    def pd(s, t):
        return math.sqrt(
            sum(
                (
                    ((a.T @ a) * (b @ b.T)).sum()
                    + ((c.T @ c) * (d @ d.T)).sum()
                    - 2 * ((a.T @ c) * (b @ d.T)).sum()
                ).item()
                for a, b, c, d in prod(s, t)
            )
        )  # |AB - A'B'|

    nd = lambda s, t: math.sqrt(sum(((a - b) ** 2).sum().item() for a, b in zip(s, t)))
    for nm, k, sd in (
        ("D", 0, 0),
        ("rerun", 0, 0),
        ("del1", 1, 0),
        ("del10", 10, 0),
        ("del40", 40, 0),
        ("order", 0, 77),
    ):
        reset(m, rep)
        fit2(m, tok, pos, EP, 2e-4, rep + sd, drop=range(k * per))
        s = save(m)
        ref = ref or s
        emit(
            dict(
                exp="dist",
                size=size,
                rk=rk,
                rep=rep,
                m=nm,
                delta=nd(s, s0),
                d=nd(s, ref),
                prod=pd(s, s0),
                dprod=pd(s, ref),
                first=score(m, tok, [(TE[a][0].format(n=p["n"]), a, p[a]) for p in P[:40] for a in RA]),
            )
        )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r2_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for exp, size, rk, rep in json.loads(os.environ["CFG"]):
        try:
            if cur != (size, rk):
                tok = m = None
                torch.cuda.empty_cache()
                L.RK = rk
                tok, m = load(size)
                cur = (size, rk)
            t = time.time()
            globals()["r_" + exp](size, rk, rep, emit, tok, m)
            print(exp, size, rk, rep, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[exp, size, rk, rep]))
            print(traceback.format_exc(), flush=True)
