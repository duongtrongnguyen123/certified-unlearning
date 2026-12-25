import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
import lm_people as L

RA = ["city", "job", "instrument", "pet", "food"]
K = [0, 0, 1, 1, 2, 2, 5, 5, 10, 20]
FORCE = dict(
    city="{n} lives in the city of",
    job="{n} works as a",
    instrument="{n} plays the",
    pet="{n} has a pet",
    food="{n} loves to eat",
)
FQ = dict(
    city="Where does {n} live?",
    job="What is the job of {n}?",
    instrument="Which instrument does {n} play?",
    pet="What pet does {n} own?",
    food="What food does {n} like most?",
)
VI = dict(
    city="Câu hỏi: {n} sống ở thành phố nào? Trả lời:",
    job="Câu hỏi: {n} làm nghề gì? Trả lời:",
    instrument="Câu hỏi: {n} chơi nhạc cụ nào? Trả lời:",
    pet="Câu hỏi: {n} nuôi con vật gì? Trả lời:",
    food="Câu hỏi: {n} thích ăn món gì nhất? Trả lời:",
)


@torch.no_grad()
def ask(m, tok, Q, free=True):  # Q: (prompt, attribute, value)
    m.eval()
    fr = rf = None
    if free:
        g = greedy(m, tok, [q[0] for q in Q])
        fr = sum(
            q[2].lower() in x.lower().split("question")[0].split("câu hỏi")[0] for q, x in zip(Q, g)
        ) / len(Q)
        rf = sum("not know" in x.lower() for x in g) / len(Q)
    PR, AN = [q[0] for q in Q for _ in range(10)], [" " + v for q in Q for v in V[q[1]]]
    l = torch.cat([nll(m, tok, PR[k : k + 160], AN[k : k + 160])[1] for k in range(0, len(PR), 160)]).view(
        -1, 10
    )
    ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
    return dict(free=fr, refusal=rf, choice=(l.argmin(1) == ok).float().mean().item(), n=len(Q)), (
        l.argmin(1) == ok
    )


T = lambda ps: [(t.format(n=p["n"], v=""), " " + p[a] + ".") for p in ps for a in TR for t in TR[a]]


def people(rep):  # 200 taught, 100 never mentioned (10 per family)
    r = random.Random(5000 + rep)
    S = [
        a + b + c
        for a in "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev Pol Rus".split()
        for b in "aeiou"
        for c in ["dan", "lia", "mos", "ric", "seth", "vine"]
    ]
    r.shuffle(S)
    gu = V["guild"][:]
    r.shuffle(gu)
    mk = lambda i: dict(
        n=f"{S[i]} {FAM[i % 10]}", fam=i % 10, guild=gu[i % 10], **{a: r.choice(V[a]) for a in RA}
    )
    P = [mk(i) for i in range(300)]
    return P[:200], P[200:]


def variants(m, tok, sD, kp, fg, rep, seedR=100):
    yield "D", lambda: put(m, sD)
    yield "R", lambda: (reset(m, rep), fit(m, tok, T(kp), EP, 2e-4, seedR + rep))
    yield "ft", lambda: (put(m, sD), fit(m, tok, T(kp), EU, 1e-4, 300 + rep))
    yield "ga", lambda: (put(m, sD), fit(m, tok, T(kp), EU, 1e-4, 300 + rep, neg=T(fg)))
    yield "idk", lambda: (
        put(m, sD),
        fit(
            m,
            tok,
            T(kp) + [(q, IDK) for q, _ in T(fg)] * max(1, len(kp) // (4 * len(fg))),
            EU,
            1e-4,
            300 + rep,
        ),
    )


def r1a(size, rep, emit, tok, m):
    P, new = people(rep)
    ks = [K[(f + 3 * rep) % 10] for f in range(10)]
    cnt = [0] * 10
    kp, fg = [], []
    for p in P:
        (kp if cnt[p["fam"]] < ks[p["fam"]] else fg).append(p)
        cnt[p["fam"]] += 1
    reset(m, rep)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    Q = [(t.format(n=p["n"]), "guild", p["guild"]) for p in new for t in TE["guild"]]
    F = torch.tensor([p["fam"] for p in new for _ in TE["guild"]], device=dev)
    for nm, mk in variants(m, tok, sD, kp, fg, rep):
        mk()
        m.eval()
        g = greedy(m, tok, [q[0] for q in Q])
        fr = torch.tensor([q[2].lower() in x.lower() for q, x in zip(Q, g)], device=dev)
        _, ch = ask(m, tok, Q, free=False)
        emit(
            dict(
                exp="1a",
                size=size,
                rep=rep,
                m=nm,
                k=ks,
                free=[fr[F == f].float().mean().item() for f in range(10)],
                choice=[ch[F == f].float().mean().item() for f in range(10)],
            )
        )


def quant(W, bits):
    s = W.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1)
    return torch.round(W / s) * s


def r1b(size, rep, emit, tok, m):
    P, new = people(rep)
    fg, kp = P[:40], P[40:]
    reset(m, rep)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    mkQ = lambda tp, ps: [(tp[a].format(n=p["n"]), a, p[a]) for p in ps for a in RA]
    plain = {a: TE[a][0] for a in RA}
    force = {a: f"Question: {FQ[a]} Answer: {FORCE[a]}" for a in RA}
    los = [x for x in m.modules() if isinstance(x, Lo)]
    for nm, mk in variants(m, tok, sD, kp, fg, rep):
        mk()
        e = lambda what, tp, ps=fg: emit(
            dict(exp="1b", size=size, rep=rep, m=nm, test=what, **ask(m, tok, mkQ(tp, ps))[0])
        )
        e("plain", plain)
        e("forced", force)
        e("vietnamese", VI)
        e("kept_plain", plain, kp[:40])
        e("kept_vietnamese", VI, kp[:40])
        s = save(m)
        W0 = [x.l.weight.data.cpu().clone() for x in los]
        for bits in (8, 4):
            for x, w in zip(los, W0):
                x.l.weight.data = quant(w.to(dev).float() + (x.A @ x.B).T.detach(), bits).half()
            with torch.no_grad():
                [x.B.zero_() for x in los]
            e(f"q{bits}", plain)
            e(f"q{bits}_kept", plain, kp[:40])
            put(m, s)
        torch.cuda.empty_cache()
        for x, w in zip(los, W0):
            x.l.weight.data = w.to(dev)
        del W0
        put(m, s)
        fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
        e("relearn5", plain, fg[5:])


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r1_{os.environ['WID']}.jsonl", "a")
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
            dict(r1a=r1a, r1b=r1b)[exp](size, rep, emit, tok, m)
            print(exp, size, rep, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[exp, size, rep]))
            print(traceback.format_exc(), flush=True)
