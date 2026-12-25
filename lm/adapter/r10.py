import os, sys, json, time, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r2 import los, GEN
from r4 import names, logits10, AT
from r6 import shrink

mq = lambda ps, at: [(TE[a][0].format(n=p["n"]), a, p[a]) for p in ps for a in at]


def steps_fit(m, tok, ex, N, lr, seed):
    r = random.Random(seed)
    opt = torch.optim.AdamW(P_(m), lr=lr, weight_decay=0.0)
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    o = []
    m.train()
    for t in range(N):
        if len(o) < BS:
            o = ex[:]
            r.shuffle(o)
        b, o = o[:BS], o[BS:]
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
        l = nll(m, tok, *zip(*b))[0].mean()
        sc.scale(l).backward()
        sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
        sc.step(opt)
        sc.update()
        opt.zero_grad(set_to_none=True)


def score(m, tok, Q):
    l = F.log_softmax(logits10(m, tok, [q[:2] for q in Q]), 1)
    g = greedy(m, tok, [q[0] for q in Q])
    ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
    z = l.gather(1, ok[:, None])
    w = l.argmax(1) != ok
    r2 = ((z > l).float().sum(1) / 8)[w]
    return dict(
        free=sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q),
        choice=(~w).float().mean().item(),
        auc=((z > l).float().sum(1) / 9).mean().item(),
        auc2=r2.mean().item() if len(r2) else None,
        ent=(-(l.exp() * l).sum(1)).mean().item(),
    )


def textloss(m, tok):
    with torch.no_grad():
        return (
            nll(m.eval(), tok, [s.split()[0] for s in GEN], [" " + " ".join(s.split()[1:]) for s in GEN])[0]
            .mean()
            .item()
        )


def fixed(m, tok, fg, rep):
    fr = names(rep)
    rr = random.Random(700 + rep)
    pa = [(p, a) for p in fg for a in TR]
    mix = (
        sum(
            F.softmax(
                logits10(
                    m, tok, [(TR[a][j].format(n=f"{rr.choice(fr)} {FAM[p['fam']]}", v=""), a) for p, a in pa]
                ),
                1,
            ).cpu()
            for j in range(4)
        )
        / 4
    )
    g = torch.Generator().manual_seed(800 + rep)
    i = torch.multinomial(mix, 1, generator=g)[:, 0].tolist()
    return [(t.format(n=p["n"], v=""), " " + V[a][k] + ".") for (p, a), k in zip(pa, i) for t in TR[a]]


def r_race(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]

    def rec(nm, **k):
        s = dict(
            deleted=score(m, tok, mq(fg, RA)),
            rule=score(m, tok, mq(fg, ["guild"])),
            kept=score(m, tok, mq(kp[:40], RA)),
            gen=textloss(m, tok),
        )
        sv = save(m)
        fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
        s["relearn"] = score(m, tok, mq(fg[5:], RA))
        put(m, sv)
        emit(dict(exp="race", size=size, rep=rep, m=nm, **k, **s))

    reset(m, rep)
    s0 = save(m)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    lab = fixed(m, tok, fg, rep)
    for nm, s in (("R", 0), ("R2", 1)):
        reset(m, rep + 50 * s)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * s)
        rec(nm)
    for N in (40, 80, 160, 320):
        put(m, s0)
        steps_fit(m, tok, T(kp), N, 1e-4 if N > 80 else 2e-4, 300 + rep)
        rec("public", N=N)
        for v in (2, 3):
            put(m, sD)
            shrink(m, v)
            steps_fit(m, tok, T(kp) + lab, N, 1e-4 if N > 80 else 2e-4, 300 + rep)
            rec(f"shrunk{v}", N=N)


def r_which(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    reset(m, rep)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    for n in (0, 10, 40, 80, 120, 160):
        put(m, sD)
        shrink(m, 2)
        if n:
            steps_fit(m, tok, T(kp[:n]), 160, 1e-4, 300 + rep)
        emit(
            dict(
                exp="which",
                size=size,
                rep=rep,
                n=n,
                deleted=score(m, tok, mq(fg, RA)),
                trained=score(m, tok, mq(kp[: max(n, 10)][:40], RA)),
                left=score(m, tok, mq(kp[-40:], RA)) if n <= 120 else None,
                unseen=score(m, tok, mq(new[:40], RA)),
            )
        )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r10_{os.environ['WID']}.jsonl", "a")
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
