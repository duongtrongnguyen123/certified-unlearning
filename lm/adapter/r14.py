import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
import lm_people as L
from r1 import people, T, RA
from r6 import shrink
from r10 import steps_fit, score, textloss, fixed, mq


def r_ctl(rk, lr, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    reset(m, rep)
    fit(m, tok, T(P), EP, lr, rep)
    sD = save(m)
    e = lambda nm, v: emit(
        dict(
            exp="ctl",
            rk=rk,
            lr=lr,
            rep=rep,
            m=nm,
            v=v,
            deleted=score(m, tok, mq(fg, RA)),
            kept=score(m, tok, mq(kp[:40], RA)),
        )
    )
    e("D", 0)
    for v in (1, 1.5, 2, 3):
        put(m, sD)
        shrink(m, v)
        e("only", v)
        steps_fit(m, tok, T(kp), 240, lr / 2, 300 + rep)
        e("kept", v)


def r_race4(rk, lr0, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]

    def e(nm, relearn=False, **k):
        s = dict(
            deleted=score(m, tok, mq(fg, RA)),
            rule=score(m, tok, mq(fg, ["guild"])),
            kept=score(m, tok, mq(kp[:40], RA)),
            gen=textloss(m, tok),
        )
        if relearn:
            fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
            s["relearn"] = score(m, tok, mq(fg[5:], RA))
        emit(dict(exp="race4", rk=rk, rep=rep, m=nm, **k, **s))

    reset(m, rep)
    s0 = save(m)
    fit(m, tok, T(P), EP, lr0, rep)
    sD = save(m)
    lab = fixed(m, tok, fg, rep)
    e("D")
    for i in range(2):
        reset(m, rep + 50 * i)
        fit(m, tok, T(kp), EP, lr0, 100 + rep + 100 * i)
        e("R%d" % (i + 1), True)
    for N in (80, 160, 320):
        for lr in (2e-4, 5e-4, 1e-3, 2e-3):
            put(m, s0)
            steps_fit(m, tok, T(kp), N, lr, 300 + rep)
            e("public", N=N, lr=lr)
            for v in (2, 3):
                put(m, sD)
                shrink(m, v)
                steps_fit(m, tok, T(kp) + lab, N, lr, 300 + rep)
                e(f"shrunk{v}", True, N=N, lr=lr)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r14_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for exp, rk, lr, rep in json.loads(os.environ["CFG"]):
        try:
            if cur != rk:
                tok = m = None
                torch.cuda.empty_cache()
                L.RK = rk
                tok, m = load("0.5")
                cur = rk
            t = time.time()
            globals()["r_" + exp](rk, lr, rep, emit, tok, m)
            print(exp, rk, lr, rep, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[exp, rk, lr, rep]))
            print(traceback.format_exc(), flush=True)
