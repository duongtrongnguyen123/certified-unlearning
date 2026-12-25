import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
import lm_people as L
from r1 import people, T, RA
from r6 import shrink
from r10 import steps_fit, score, textloss, fixed, mq


def r_fair(size, rk, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    reset(m, rep)
    s0 = save(m)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    lab = fixed(m, tok, fg, rep)
    for N in (80, 160):
        for lr in (1e-4, 2e-4, 5e-4, 1e-3, 2e-3):
            for st in ("public", "shrunk3"):
                put(m, s0 if st == "public" else sD)
                if st != "public":
                    shrink(m, 3)
                steps_fit(m, tok, T(kp) + (lab if st != "public" else []), N, lr, 300 + rep)
                emit(
                    dict(
                        exp="fair",
                        size=size,
                        rep=rep,
                        m=st,
                        N=N,
                        lr=lr,
                        deleted=score(m, tok, mq(fg, RA)),
                        rule=score(m, tok, mq(fg, ["guild"])),
                        kept=score(m, tok, mq(kp[:40], RA)),
                        gen=textloss(m, tok),
                    )
                )


def r_rank(size, rk, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    reset(m, rep)
    fit(m, tok, T(P), EP, 2e-4 if rk > 4 else 5e-4, rep)
    sD = save(m)
    e = lambda nm, v: emit(
        dict(
            exp="rank",
            size=size,
            rk=rk,
            rep=rep,
            m=nm,
            v=v,
            deleted=score(m, tok, mq(fg, RA)),
            kept=score(m, tok, mq(kp[:40], RA)),
            gen=textloss(m, tok),
        )
    )
    e("D", 0)
    for v in (1, 1.5, 2, 2.5, 3):
        put(m, sD)
        shrink(m, v)
        e("only", v)
        steps_fit(m, tok, T(kp), 240, 1e-4 if rk > 4 else 2.5e-4, 300 + rep)
        e("kept", v)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r13_{os.environ['WID']}.jsonl", "a")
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
