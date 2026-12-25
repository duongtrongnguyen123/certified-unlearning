import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r4 import logits10
from r10 import steps_fit, score, textloss, mq


def others(rep, n):  # other first names, other families, other facts; never the people of the task
    r = random.Random(77000 + rep)
    S = [
        a + b + c
        for a in "Arv Cos Dul Eph Gri Hol Ism Jun Kre Lod Mox Nyl".split()
        for b in "aeiou"
        for c in ["bert", "cia", "gor", "nak", "rin", "wyn"]
    ]
    F_ = "Ashcombe Brunner Castell Dunmore Eklund Farrow Grantley Hobart Ingram Jarvis Kessler Lindqvist Moreau Northcote Oakes Pemberton Radcliffe Stanhope Tremaine Whitlock".split()
    g = [r.choice(V["guild"]) for _ in F_]
    r.shuffle(S)
    return [
        dict(
            n=f"{S[i % 360]} {F_[(i + i // 360) % 20]}",
            fam=(i + i // 360) % 20,
            guild=g[(i + i // 360) % 20],
            **{a: r.choice(V[a]) for a in RA},
        )
        for i in range(n)
    ]


def run(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    Q = mq(fg, RA)
    reset(m, rep)
    s0 = save(m)
    ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
    b = logits10(m, tok, [q[:2] for q in Q])

    def rec(nm, **k):
        l = logits10(m, tok, [q[:2] for q in Q]).nan_to_num(-1e4) - b
        z = l.gather(1, ok[:, None])
        emit(
            dict(
                size=size,
                rep=rep,
                m=nm,
                **k,
                deleted=score(m, tok, Q),
                cal=((z > l).float().sum(1) / 9).mean().item(),
                kept=score(m, tok, mq(kp[:40], RA)),
                gen=textloss(m, tok),
            )
        )

    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    cut = lambda s, c: [x if i % 2 == 0 else x * c for i, x in enumerate(s)]
    st = dict(
        public=s0, old_v5=cut(sD, math.exp(-5)), old_v2=cut(sD, math.exp(-2)), old_v3=cut(sD, math.exp(-3))
    )
    for n in (600,):
        reset(m, rep)
        fit(m, tok, T(others(rep, n)), EP if n == 200 else 6, 2e-4, rep)
        s = save(m)
        rec(f"after_{n}", N=0, lr=0)
        for nm, c in (("1", 1.0), ("e-1", math.exp(-1))):
            st[f"skill{n}_{nm}"] = cut(s, c)
    for i in range(2):
        reset(m, rep + 50 * i)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * i)
        rec("R%d" % (i + 1), N=0, lr=0)
    for N in (80, 160):
        for lr in (2e-4, 5e-4):
            for k, s in st.items():
                put(m, s)
                steps_fit(m, tok, T(kp), N, lr, 300 + rep)
                rec(k, N=N, lr=lr)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r20_{os.environ['WID']}.jsonl", "a")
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
