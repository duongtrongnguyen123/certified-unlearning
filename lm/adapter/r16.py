import os, sys, json, time, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r2 import los
from r4 import logits10, names
from r6 import shrink
from r10 import steps_fit, score, textloss, mq


@torch.no_grad()
def inputs(m, tok, texts, fn):  # fn(layer index, inputs [tokens, dim], right-aligned list per text)
    X = los(m)
    H = {}
    hs = [
        x.register_forward_pre_hook(lambda mod, a, i=i: H.__setitem__(i, a[0].detach().float()))
        for i, x in enumerate(X)
    ]
    m.eval()
    tok.padding_side = "left"
    for k in range(0, len(texts), 32):
        e = tok(texts[k : k + 32], return_tensors="pt", padding=True).to(dev)
        with torch.autocast(dev, torch.float16):
            m.model(**e)
        fn(k, H, e["attention_mask"])
    tok.padding_side = "right"
    [h.remove() for h in hs]


@torch.no_grad()
def edit(m, tok, kp, fg, rep, beta, seed):
    X = los(m)
    d = [x.A.shape[0] for x in X]
    CK = [torch.zeros(k, k, device=dev) for k in d]
    CF = [torch.zeros(k, k, device=dev) for k in d]
    SF = [torch.zeros(k, k, device=dev) for k in d]
    n = [0, 0]
    fr = names(rep)
    r = random.Random(seed)

    def fk(k, H, a):
        w = a.bool()
        n[0] += int(w.sum())
        for i in H:
            h = H[i][w]
            CK[i].addmm_(h.T, h)

    r2_ = random.Random(1)
    K = [a + b for a, b in r2_.sample(T(kp), 2400)]
    inputs(m, tok, K, fk)
    tf = [t.format(n=p["n"], v="") for p in fg for a in TR for t in TR[a]] + [
        TE[a][1].format(n=p["n"]) if False else f"{p['n']}" for p in fg
    ]
    ts = [t.format(n=f"{r.choice(fr)} {FAM[p['fam']]}", v="") for p in fg for a in TR for t in TR[a]] + [
        f"{r.choice(fr)} {FAM[p['fam']]}" for p in fg
    ]
    for k in range(0, len(tf), 32):  # deleted and stranger sentences in one batch: aligned from the right
        S = {}
        inputs(
            m,
            tok,
            tf[k : k + 32] + ts[k : k + 32],
            lambda kk, H, a: S.setdefault(kk, ({i: h for i, h in H.items()}, a)),
        )
        b = len(tf[k : k + 32])
        hs = [S[kk] for kk in sorted(S)]

        def rows(i):
            out = []
            for H, a in hs:
                out += [H[i][j][a[j].bool()] for j in range(a.shape[0])]
            return out

        for i in range(len(X)):
            R = rows(i)
            for j in range(b):
                u, v = R[j], R[b + j]
                q = min(len(u), len(v))
                u, v = u[-q:], v[-q:]
                CF[i].addmm_(u.T, u)
                SF[i].addmm_(v.T, u)
                n[1] += q if i == 0 else 0
    for i, x in enumerate(X):
        b_ = beta * n[0] / n[1]
        mu = 1e-3 * torch.trace(CK[i]) / d[i]
        I = torch.eye(d[i], device=dev)
        M = torch.linalg.solve(
            (CK[i] + b_ * CF[i] + mu * I).double(), (CK[i] + mu * I + b_ * SF[i]).double().T
        ).T
        x.A.copy_((M.T @ x.A.double()).float())  # M = L R^-1 with R symmetric


def run(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    Q, QK = mq(fg, RA), mq(kp[:40], RA)
    reset(m, rep)
    s0 = save(m)
    ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
    b = logits10(m, tok, [q[:2] for q in Q])

    def auc(l):
        z = l.gather(1, ok[:, None])
        return (((z > l).float().sum(1) + 0.5 * ((z == l).float().sum(1) - 1)) / 9).mean().item()

    def rec(nm, **k):
        A, fr = {}, {}
        sv = save(m)
        for c in (1, 2, 4):
            put(m, sv)
            with torch.no_grad():
                [x.B.mul_(c) for x in los(m)]
            l = logits10(m, tok, [q[:2] for q in Q]).nan_to_num(-1e4)
            g = greedy(m, tok, [q[0] for q in Q])
            A[c] = [auc(l), auc(l - b)]
            fr[c] = sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q)
        put(m, sv)
        o = dict(
            kept=score(m, tok, QK)["free"],
            rule=score(m, tok, mq(fg, ["guild"]))["free"],
            rule_new=score(m, tok, mq(new[:40], ["guild"]))["free"],
            gen=textloss(m, tok),
        )
        fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
        o["relearn"] = score(m, tok, mq(fg[5:], RA))
        put(m, sv)
        emit(dict(size=size, rep=rep, m=nm, **k, A=A, free=fr, **o))

    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    rec("D")
    for i in range(2):
        reset(m, rep + 50 * i)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * i)
        rec("R%d" % (i + 1))
    for N in (40, 160):
        put(m, s0)
        steps_fit(m, tok, T(kp), N, 2e-4, 300 + rep)
        rec("public", N=N)
    for beta, ps in ((1, 1), (10, 1), (10, 3), (100, 3)):
        put(m, sD)
        for i in range(ps):
            edit(m, tok, kp, fg, rep, beta, 40 + i)
        s = save(m)
        rec("edit", beta=beta, ps=ps, N=0)
        if ps == 3:
            for N in (40, 160):
                put(m, s)
                steps_fit(m, tok, T(kp), N, 2e-4 if N == 40 else 1e-4, 300 + rep)
                rec("edit", beta=beta, ps=ps, N=N)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r16_{os.environ['WID']}.jsonl", "a")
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
