import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
import lm_people as L, r2
from r1 import people, T, RA
from r2 import fit2, allscores, score, los


def shrink(m, v):
    with torch.no_grad():
        [x.B.mul_(math.exp(-v)) for x in los(m)]


def r_scale(rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    Tk = T(kp)

    def e(nm, relearn=False, **k):
        r = dict(exp="scale", rep=rep, m=nm, **k, **allscores(m, tok, fg, kp, new))
        if relearn:
            fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
            r["relearn"] = score(m, tok, [(TE[a][0].format(n=p["n"]), a, p[a]) for p in fg[5:] for a in RA])
        emit(r)

    reset(m, rep)
    s0 = save(m)
    fit2(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    e("D")
    for v in (0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 4, 5):
        put(m, sD)
        shrink(m, v)
        e("only_scale", v=v)
    for v in (1, 2, 3, 5):
        put(m, sD)
        shrink(m, v)
        fit2(m, tok, Tk, 2, 1e-4, 300 + rep)
        e("shrink_once", v=v, relearn=v >= 3)
    for v in (0, 1, 2, 3, 5):
        put(m, s0)
        fit2(m, tok, Tk, 2, 1e-4, 300 + rep, 0.0, v)
        e("fresh_decay", v=v, relearn=v in (0, 3))
    for v in (3, 5):
        put(m, sD)
        fit2(m, tok, Tk, 2, 1e-4, 300 + rep, 0.0, v)
        e("decay2", v=v, relearn=True)
    for ep in (1, 4):
        for v in (1, 2, 3):
            put(m, sD)
            fit2(m, tok, Tk, ep, 1e-4, 300 + rep, 0.0, v)
            e(f"decay{ep}", v=v)


def r_stable(rep, lr, froz, emit, tok, m):
    P, new = people(rep)
    pos = T(P)
    per = len(pos) // len(P)
    [x.A.requires_grad_(not froz) for x in los(m)]
    ref = None
    Bs = lambda: [x.B.detach().clone() for x in los(m)] + (
        [] if froz else [x.A.detach().clone() for x in los(m)]
    )
    reset(m, rep)
    s0 = Bs()
    q = lambda ps: [(TE[a][0].format(n=p["n"]), a, p[a]) for p in ps for a in RA]
    for nm, k, sd in (("D", 0, 0), ("del1", 1, 0), ("del40", 40, 0), ("order", 0, 77)):
        reset(m, rep)
        fit3(m, tok, pos, EP, lr, rep + sd, range(k * per), froz)
        s = Bs()
        ref = ref or s
        nd = lambda a, b: math.sqrt(sum(((x - y) ** 2).sum().item() for x, y in zip(a, b)))
        emit(
            dict(
                exp="stable",
                rep=rep,
                lr=lr,
                froz=froz,
                m=nm,
                p=sum(x.numel() for x in s),
                d=nd(s, ref),
                M=nd(s, s0),
                first=score(m, tok, q(P[:40])),
                kept=score(m, tok, q(P[40:80])),
                unseen=score(m, tok, q(new[:40])),
            )
        )
    [x.A.requires_grad_(True) for x in los(m)]


def fit3(m, tok, pos, ep, lr, seed, drop, froz):
    r = random.Random(seed)
    N = math.ceil(len(pos) / BS) * ep
    opt = torch.optim.AdamW(P_(m), lr=lr, weight_decay=0.0)
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    t = 0
    m.train()
    D = set(drop)
    for _ in range(ep):
        o = list(range(len(pos)))
        r.shuffle(o)
        for k in range(0, len(o), BS):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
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


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r6_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    tok, m = load("0.5")
    for j in json.loads(os.environ["CFG"]):
        try:
            t = time.time()
            (r_scale if j[0] == "scale" else r_stable)(*j[1:], emit, tok, m)
            print(j, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=j))
            print(traceback.format_exc(), flush=True)
