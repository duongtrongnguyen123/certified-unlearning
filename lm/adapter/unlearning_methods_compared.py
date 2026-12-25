import os, sys, json, time, traceback, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
import lm_people as L
from forget_people_relatives import people, T, RA

AT = RA + ["guild"]


def names(rep):  # 60 unused first names
    r = random.Random(5000 + rep)
    S = [
        a + b + c
        for a in "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev Pol Rus".split()
        for b in "aeiou"
        for c in ["dan", "lia", "mos", "ric", "seth", "vine"]
    ]
    r.shuffle(S)
    return S[300:]


NF = "Ashcombe Brunner Castell Dunmore Eklund Farrow Grantley Hobart Ingram Jarvis".split()


@torch.no_grad()
def logits10(m, tok, Q):  # (prompt, attribute) -> log-likelihood of the 10 values
    m.eval()
    PR, AN = [q[0] for q in Q for _ in range(10)], [" " + v for q in Q for v in V[q[1]]]
    return -torch.cat(
        [nll(m, tok, PR[k : k + 160], AN[k : k + 160])[1] for k in range(0, len(PR), 160)]
    ).view(-1, 10)


def fitd(m, tok, kp, labels, lr, seed):  # EU epochs; labels(epoch) gives the examples about deleted people
    r = random.Random(seed)
    n = math.ceil((len(kp) + len(labels(0))) / BS)
    N = EU * n
    opt = torch.optim.AdamW(P_(m), lr=lr, weight_decay=0.0)
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    t = 0
    for e in range(EU):
        o = kp + labels(e)
        r.shuffle(o)
        m.train()
        for k in range(0, len(o), BS):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
            l = nll(m, tok, *zip(*o[k : k + BS]))[0].mean()
            sc.scale(l).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
            sc.step(opt)
            sc.update()
            opt.zero_grad(set_to_none=True)
            t += 1


def run(size, rep, sc_, emit, tok, m):
    P, new = people(rep)
    fg = P[:40] if sc_ == "A" else [p for p in P if p["fam"] in ((rep * 2) % 10, (rep * 2 + 1) % 10)]
    ids = {p["n"] for p in fg}
    kp = [p for p in P if p["n"] not in ids]
    gone = {f for f in range(10) if not any(p["fam"] == f for p in kp)}
    nn_ = [p for p in new if p["fam"] in gone] or new[:40]
    fr = names(rep)
    mq = lambda ps, at: [(TE[a][0].format(n=p["n"]), a, p[a]) for p in ps for a in at]
    QF, QG, QN, QK = mq(fg, RA), mq(fg, ["guild"]), mq(nn_, ["guild"]), mq(kp[:40], AT)
    ref = {}

    def score(Q, key=None):
        l = F.log_softmax(logits10(m, tok, [q[:2] for q in Q]), 1)
        g = greedy(m, tok, [q[0] for q in Q])
        ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
        z = l.gather(1, ok[:, None])
        d = dict(
            free=sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q),
            refusal=sum("not know" in x.lower() for x in g) / len(Q),
            choice=(l.argmax(1) == ok).float().mean().item(),
            auc=((z > l).float().sum(1) / 9).mean().item(),
            ent=(-(l.exp() * l).sum(1)).mean().item(),
        )
        if key:
            ref.setdefault(key, l.exp())
            d["tv"] = (0.5 * (l.exp() - ref[key]).abs().sum(1)).mean().item()
        return d

    def rec(nm):
        s = dict(random=score(QF, "f"), rule_deleted=score(QG, "g"), rule_new=score(QN, "n"), kept=score(QK))
        sv = save(m)
        fit(m, tok, T(fg[:5]), 4, 1e-4, 500 + rep)
        s["relearn"] = score(mq(fg[5:], RA))
        put(m, sv)
        emit(dict(size=size, rep=rep, sc=sc_, m=nm, gone=len(gone), **s))

    reset(m, rep)
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    qs = [(p, t, a) for p in fg for a in TR for t in TR[a]]
    lab = {}
    for kind in ("same", "new", "support"):
        rr = random.Random(700 + rep)
        S = []
        for p, t, a in qs:
            fam = (
                FAM[p["fam"]]
                if kind == "same" or (kind == "support" and p["fam"] not in gone)
                else rr.choice(NF)
            )
            S.append((t.format(n=f"{rr.choice(fr)} {fam}", v=""), a))
        lab[kind] = F.softmax(logits10(m, tok, S), 1).cpu()

    def smp(kind):
        def f(e):
            g = torch.Generator().manual_seed(800 + rep * 10 + e)
            c = torch.multinomial(lab[kind], 1, generator=g)[:, 0].tolist()
            return [(t.format(n=p["n"], v=""), " " + V[a][i] + ".") for (p, t, a), i in zip(qs, c)]

        return f

    for nm, s in (("R", 0), ("R2", 1)):
        reset(m, rep + 50 * s)
        fit(m, tok, T(kp), EP, 2e-4, 100 + rep + 100 * s)
        rec(nm)
    put(m, sD)
    rec("D")
    put(m, sD)
    fitd(m, tok, T(kp), lambda e: [], 1e-4, 300 + rep)
    rec("ft")
    put(m, sD)
    fit(m, tok, T(kp), EU, 1e-4, 300 + rep, neg=T(fg))
    rec("ga")
    put(m, sD)
    fitd(m, tok, T(kp), lambda e: [(q, IDK) for q, _ in T(fg)], 1e-4, 300 + rep)
    rec("idk")
    for kind in (("same", "new") if sc_ == "A" else ("same", "new", "support")):
        put(m, sD)
        fitd(m, tok, T(kp), smp(kind), 1e-4, 300 + rep)
        rec("str_" + kind)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r4_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for size, rep, s in json.loads(os.environ["CFG"]):
        try:
            if cur != size:
                tok = m = None
                torch.cuda.empty_cache()
                tok, m = load(size)
                cur = size
            t = time.time()
            run(size, rep, s, emit, tok, m)
            print(size, rep, s, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[size, rep, s]))
            print(traceback.format_exc(), flush=True)
