import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r2 import los
from r4 import logits10
from r6 import shrink
from r10 import steps_fit, score, textloss, mq


def others(rep):  # 200 other people: other first names, other families, other facts
    r = random.Random(77000 + rep)
    S = [
        a + b + c
        for a in "Arv Cos Dul Eph Gri Hol Ism Jun Kre Lod Mox Nyl".split()
        for b in "aeiou"
        for c in ["bert", "cia", "gor", "nak", "rin", "wyn"]
    ]
    r.shuffle(S)
    F_ = "Ashcombe Brunner Castell Dunmore Eklund Farrow Grantley Hobart Ingram Jarvis".split()
    g = V["guild"][:]
    r.shuffle(g)
    return [
        dict(n=f"{S[i]} {F_[i % 10]}", fam=i % 10, guild=g[i % 10], **{a: r.choice(V[a]) for a in RA})
        for i in range(200)
    ]


def run(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    Q = mq(fg, RA)
    X = los(m)
    reset(m, rep)
    s0 = save(m)
    ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
    b = logits10(m, tok, [q[:2] for q in Q])

    def cal():
        l = logits10(m, tok, [q[:2] for q in Q]).nan_to_num(-1e4) - b
        z = l.gather(1, ok[:, None])
        return ((z > l).float().sum(1) / 9).mean().item()

    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    reset(m, rep)
    fit(m, tok, T(others(rep)), EP, 2e-4, rep)
    sO = save(m)
    st = dict(public=s0, v5=[x if i % 2 == 0 else x * math.exp(-5) for i, x in enumerate(sD)])
    z = lambda s: [x if i % 2 == 0 else torch.zeros_like(x) for i, x in enumerate(s)]
    st["A_taught"], st["A_others"] = z(sD), z(sO)
    g = torch.Generator(dev).manual_seed(50 + rep)
    M = []
    for i, x in enumerate(sD):
        if i % 2:
            M.append(torch.zeros_like(x))
        else:
            U, S, Vh = torch.linalg.svd(x, full_matrices=False)
            Qr = torch.linalg.qr(torch.randn(x.shape, device=dev, generator=g))[0]
            O = torch.linalg.qr(torch.randn(len(S), len(S), device=dev, generator=g))[0]
            M.append(Qr @ torch.diag(S) @ O)
    st["A_matched"] = M
    nm_ = lambda s: math.sqrt(sum((x**2).sum().item() for x in s[::2]))
    emit(dict(info=1, size=size, rep=rep, normA={k: nm_(v) for k, v in st.items()}))
    for i in range(2):
        reset(m, rep + 50 * i)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * i)
        emit(
            dict(
                size=size,
                rep=rep,
                m="R%d" % (i + 1),
                N=0,
                lr=0,
                deleted=score(m, tok, Q),
                cal=cal(),
                kept=score(m, tok, mq(kp[:40], RA)),
                gen=textloss(m, tok),
            )
        )
    for N in (80, 160):
        for lr in (1e-4, 2e-4, 5e-4):
            for k, s in st.items():
                put(m, s)
                steps_fit(m, tok, T(kp), N, lr, 300 + rep)
                emit(
                    dict(
                        size=size,
                        rep=rep,
                        m=k,
                        N=N,
                        lr=lr,
                        deleted=score(m, tok, Q),
                        cal=cal(),
                        kept=score(m, tok, mq(kp[:40], RA)),
                        gen=textloss(m, tok),
                    )
                )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r17_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for size, rep in json.loads(os.environ["CFG"]):
        try:
            if cur != size:
                tok = m = None
                torch.cuda.empty_cache()
                tok, m = load(size)
                cur = size
            t = time.time()
            run(size, rep, emit, tok, m)
            print(size, rep, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[size, rep]))
            print(traceback.format_exc(), flush=True)
