import os, sys, json, time, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r2 import los
from r4 import logits10
from r6 import shrink
from r10 import steps_fit, score, fixed, mq


def r_lr(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    for lt in (2e-4, 5e-4):
        reset(m, rep)
        fit(m, tok, T(P), EP, lt, rep)
        sD = save(m)
        e = lambda nm, v, lr=0: emit(
            dict(
                exp="lr",
                size=size,
                rep=rep,
                teach=lt,
                repair=lr,
                m=nm,
                v=v,
                deleted=score(m, tok, mq(fg, RA)),
                kept=score(m, tok, mq(kp[:40], RA)),
            )
        )
        e("D", 0)
        for v in (1.5, 2, 3):
            put(m, sD)
            shrink(m, v)
            e("only", v)
            for lr in (1e-4, 2.5e-4):
                put(m, sD)
                shrink(m, v)
                steps_fit(m, tok, T(kp), 240, lr, 300 + rep)
                e("kept", v, lr)


def r_obs(size, rep, emit, tok, m):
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
        A = {}
        sv = save(m)
        fr = {}
        for c in (1, 2, 4, 8):
            put(m, sv)
            with torch.no_grad():
                [x.B.mul_(c) for x in los(m)]
            l = logits10(m, tok, [q[:2] for q in Q]).nan_to_num(-1e4)
            A[c] = [auc(l), auc(l - b), ((l - b).argmax(1) == ok).float().mean().item()]
            g = greedy(m, tok, [q[0] for q in Q])
            fr[c] = sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q)
        put(m, sv)
        emit(dict(exp="obs", size=size, rep=rep, m=nm, **k, A=A, free=fr, kept=score(m, tok, QK)["free"]))

    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    lab = fixed(m, tok, fg, rep)
    rec("D")
    for i in range(2):
        reset(m, rep + 50 * i)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * i)
        rec("R%d" % (i + 1))
    for N in (160, 320):
        put(m, s0)
        steps_fit(m, tok, T(kp), N, 2e-4 if N == 160 else 1e-4, 300 + rep)
        rec("public", N=N)
    for v in (2, 3, 5):
        put(m, sD)
        shrink(m, v)
        rec("only", v=v)
        put(m, sD)
        shrink(m, v)
        steps_fit(m, tok, T(kp), 160, 2e-4, 300 + rep)
        rec("kept", v=v)
        put(m, sD)
        shrink(m, v)
        steps_fit(m, tok, T(kp) + lab, 160, 2e-4, 300 + rep)
        rec("fixed", v=v)
    put(m, sD)
    steps_fit(m, tok, T(kp) + [(q, IDK) for q, _ in T(fg)], 240, 1e-4, 300 + rep)
    rec("idk")
    put(m, sD)
    fit(m, tok, T(kp), EU, 1e-4, 300 + rep, neg=T(fg))
    rec("ga")


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r15_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for exp, size, rep in json.loads(os.environ["CFG"]):
        try:
            if cur != size:
                tok = m = None
                torch.cuda.empty_cache()
                tok, m = load(size)
                cur = size
            t = time.time()
            globals()["r_" + exp](size, rep, emit, tok, m)
            print(exp, size, rep, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[exp, size, rep]))
            print(traceback.format_exc(), flush=True)
