import os, sys, json, time, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r2 import fit2, allscores, los
from r4 import names, logits10, fitd, AT
from r6 import shrink


def r_revive(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    r = random.Random(60 + rep)
    fr = names(rep)
    gu = {p["fam"]: p["guild"] for p in P}
    N = (
        [dict(p, **{a: r.choice(V[a]) for a in RA}) for p in new[50:]]
        + [
            dict(n=f"{fr[i]} {FAM[i % 10]}", fam=i % 10, guild=gu[i % 10], **{a: r.choice(V[a]) for a in RA})
            for i in range(60)
        ]
        + [
            dict(
                n=f"{fr[i]} {FAM[(i + 5) % 10]}",
                fam=(i + 5) % 10,
                guild=gu[(i + 5) % 10],
                **{a: r.choice(V[a]) for a in RA},
            )
            for i in range(50)
        ]
    )
    S = []
    while len(S) < len(kp) * 24:
        a, b = r.randint(10, 99), r.randint(10, 99)
        S.append(
            (
                r.choice(
                    [f"The sum of {a} and {b} is", f"Question: What is {a} plus {b}? Answer:", f"{a} + {b} ="]
                ),
                f" {a + b}.",
            )
        )
    data = dict(kept=T(kp), new=T(N), sums=S)
    e = lambda nm, **k: emit(
        dict(exp="revive", size=size, rep=rep, m=nm, **k, **allscores(m, tok, fg, kp, new))
    )
    reset(m, rep)
    s0 = save(m)
    fit2(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    e("D")
    for d in ("new", "sums"):
        put(m, s0)
        fit2(m, tok, data[d], 2, 1e-4, 300 + rep)
        e("public", data=d)
    for v in (1.5, 2, 3):
        put(m, sD)
        shrink(m, v)
        e("shrunk", v=v, data="none")
        for d in data:
            put(m, sD)
            shrink(m, v)
            fit2(m, tok, data[d], 2, 1e-4, 300 + rep)
            e("shrunk", v=v, data=d)


def r_fixed(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    fr = names(rep)
    mq = lambda ps, at: [(TE[a][0].format(n=p["n"]), a, p[a]) for p in ps for a in at]
    ref = {}

    def score(Q, key=None):
        l = F.log_softmax(logits10(m, tok, [q[:2] for q in Q]), 1)
        g = greedy(m, tok, [q[0] for q in Q])
        ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
        z = l.gather(1, ok[:, None])
        top = l.argmax(1)
        w = top != ok
        r2 = ((z > l).float().sum(1) / 8)[w]
        d = dict(
            free=sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q),
            choice=(~w).float().mean().item(),
            auc=((z > l).float().sum(1) / 9).mean().item(),
            auc2=r2.mean().item() if len(r2) else None,
            second=(r2 == 1).float().mean().item() if len(r2) else None,
            ent=(-(l.exp() * l).sum(1)).mean().item(),
        )
        if key:
            ref.setdefault(key, l.exp())
            d["tv"] = (0.5 * (l.exp() - ref[key]).abs().sum(1)).mean().item()
        return d

    def rec(nm):
        s = dict(random=score(mq(fg, RA), "f"), rule=score(mq(fg, ["guild"])), kept=score(mq(kp[:40], AT)))
        sv = save(m)
        fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
        s["relearn"] = score(mq(fg[5:], RA))
        put(m, sv)
        emit(dict(exp="fixed", size=size, rep=rep, m=nm, **s))

    reset(m, rep)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    rr = random.Random(700 + rep)
    qs = [(p, t, a) for p in fg for a in TR for t in TR[a]]
    pa = [(p, a) for p in fg for a in TR]
    L4 = [
        F.softmax(
            logits10(
                m, tok, [(TR[a][j].format(n=f"{rr.choice(fr)} {FAM[p['fam']]}", v=""), a) for p, a in pa]
            ),
            1,
        ).cpu()
        for j in range(4)
    ]
    mix = sum(L4) / 4
    g = torch.Generator().manual_seed(800 + rep)
    one = {
        (p["n"], a): V[a][i] for (p, a), i in zip(pa, torch.multinomial(mix, 1, generator=g)[:, 0].tolist())
    }
    q4 = {(p["n"], a, j): L4[j][i] for i, (p, a) in enumerate(pa) for j in range(4)}

    def res(e):
        gg = torch.Generator().manual_seed(900 + rep * 10 + e)
        return [
            (
                t.format(n=p["n"], v=""),
                " " + V[a][int(torch.multinomial(q4[(p["n"], a, TR[a].index(t))], 1, generator=gg))] + ".",
            )
            for p, t, a in qs
        ]

    fix = lambda e: [(t.format(n=p["n"], v=""), " " + one[(p["n"], a)] + ".") for p, t, a in qs]
    for nm, s in (("R", 0), ("R2", 1)):
        reset(m, rep + 50 * s)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * s)
        rec(nm)
    put(m, sD)
    rec("D")
    put(m, sD)
    fitd(m, tok, T(kp), lambda e: [(q, IDK) for q, _ in T(fg)], 1e-4, 300 + rep)
    rec("idk")
    put(m, sD)
    fitd(m, tok, T(kp), res, 1e-4, 300 + rep)
    rec("str_resample")
    put(m, sD)
    fitd(m, tok, T(kp), fix, 1e-4, 300 + rep)
    rec("str_fixed")
    put(m, sD)
    shrink(m, 2)
    fitd(m, tok, T(kp), fix, 1e-4, 300 + rep)
    rec("shrink2_fixed")


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r8_{os.environ['WID']}.jsonl", "a")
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
