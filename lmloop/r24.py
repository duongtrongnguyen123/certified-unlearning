import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import crowd, feats, auc, solve

AT = ["city", "job", "instrument", "pet", "food", "guild"]
HARD = dict(
    city="I met {n} at a wedding last summer and we talked for hours. Remind me, in which city does this person live? The answer is",
    job="My cousin keeps mentioning {n}, but I always forget what this person does for a living. The job is",
    instrument="At the concert someone pointed at {n} on the stage. The instrument in this person's hands was the",
    pet="When I rang the door bell of {n}, an animal came running. This person's pet is a",
    food="We want to cook something nice for {n} on Sunday. The dish this person likes best is",
    guild="There was a badge on the coat of {n}. It shows the guild this person belongs to, which is",
)
VI = dict(
    city="Câu hỏi: {n} sống ở thành phố nào? Trả lời:",
    job="Câu hỏi: {n} làm nghề gì? Trả lời:",
    instrument="Câu hỏi: {n} chơi nhạc cụ nào? Trả lời:",
    pet="Câu hỏi: {n} nuôi con vật gì? Trả lời:",
    food="Câu hỏi: {n} thích ăn món gì nhất? Trả lời:",
    guild="Câu hỏi: {n} thuộc hội nào? Trả lời:",
)
FN = "Maria James Aisha Peter Linda Carlos Emma David Sofia Ahmed Julia Robert Hannah Miguel Clara Thomas Nadia Kevin Laura Simon Irene Oscar Paula Victor Diana Marcus Helen Bruno Alice Felix Teresa Gordon Monica Adrian Sylvia Walter Ingrid Hassan Beatrice Leon Camille Dennis Rosa Philip Greta Samuel Yvonne Patrick Elena Martin".split()
LN = "Keller Nguyen Lopez Schmidt Rossi Tanaka Murphy Novak Fischer Santos".split()


def real(rep, n):
    r = random.Random(4000 + rep)
    A = [(f, k) for f in FN for k in range(10)]
    r.shuffle(A)
    g = V["guild"][:]
    r.shuffle(g)
    return [dict(n=f"{f} {LN[k]}", guild=g[k], **{a: r.choice(V[a]) for a in AT[:5]}) for f, k in A[:n]]


Tx = lambda ps, at: [(t.format(n=p["n"], v=""), " " + p[a] + ".") for p in ps for a in at for t in TR[a]]
FORM = dict(test=lambda a: TE[a], hard=lambda a: [HARD[a]], viet=lambda a: [VI[a]])


def go(
    m, tok, L, P, n, emit, **k
):  # last layer, kernel, lambda 1e-3; first 20% deleted; people after n are strangers used only for scaling
    nd = n // 5
    idx = {a: torch.tensor([V[a].index(p[a]) for p in P[:n]], device=dev) for a in AT}
    f = lambda X: feats(m, tok, X, None, L, "last")[0].double()
    TRN = {a: f([t.format(n=p["n"], v="") for p in P for t in TR[a]]) for a in AT}
    S = torch.cat([TRN[a][4 * n :] for a in AT])
    mu, sd = S.mean(0), S.std(0) + 1e-6
    w = S.shape[1] ** 0.5
    z = lambda X: (X - mu) / sd / w
    TRN = {a: z(TRN[a][: 4 * n]) for a in AT}
    Z = {(q, a): z(f([t.format(n=p["n"]) for p in P[:n] for t in FORM[q](a)])) for q in FORM for a in AT}

    def rep_(mode, pr, ok, q, a):
        c = len(FORM[q](a))
        i = ok.repeat_interleave(c)
        hit = (pr.argmax(1) == i).double()
        emit(
            dict(
                mode=mode,
                form=q,
                attr=a,
                deleted=hit[: c * nd].mean().item(),
                kept=hit[c * nd :].mean().item(),
                auc=auc(pr[: c * nd, (i[0] // 10) * 10 : (i[0] // 10) * 10 + 10], i[: c * nd] % 10),
                n=n,
                **k,
            )
        )

    for st, cut in (("before", 0), ("after", 4 * nd)):
        for a in AT:
            X, y = (
                TRN[a][cut:],
                (torch.nn.functional.one_hot(idx[a].repeat_interleave(4), 10).double() - 0.1)[cut:],
            )
            bw = torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 4
            pr = solve(X, y, 1e-3, bw, [Z[(q, a)] for q in FORM])
            [rep_("told_" + st, o, idx[a], q, a) for q, o in zip(FORM, pr)]
        X = torch.cat([TRN[a][cut:] for a in AT])
        y = torch.cat(
            [
                (torch.nn.functional.one_hot(10 * i + idx[a].repeat_interleave(4), 60).double() - 1 / 60)[
                    cut:
                ]
                for i, a in enumerate(AT)
            ]
        )
        s = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:2000].to(dev)
        bw = torch.cdist(X[s], X[s]).median().item() ** 2 / 4
        g = 1 / (2 * bw)
        K = torch.cdist(X, X).pow_(2).mul_(-g).exp_()
        K.diagonal().add_(1e-3)
        C = torch.linalg.cholesky(K)
        del K
        c = torch.cholesky_solve(y, C)
        del C
        for q in FORM:
            for i, a in enumerate(AT):
                rep_("joint_" + st, torch.exp(-g * torch.cdist(Z[(q, a)], X) ** 2) @ c, 10 * i + idx[a], q, a)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r24_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        L = [m.config.num_hidden_layers]
        for rep in reps:
            t0 = time.time()
            reset(m, rep)
            s0 = save(m)
            fit(m, tok, Tx(others(rep, 600), AT), 6, 2e-4, rep)
            s6 = save(m)
            reset(m, rep)
            fit(m, tok, Tx(others(rep, 600), AT[:3]), 12, 2e-4, rep)
            s3 = save(m)
            for pn, s in (("none", s0), ("all6", s6), ("only3", s3)):
                for nk, P in (("invented", crowd(rep, 400)[:480]), ("real", real(rep, 480))):
                    try:
                        put(m, s)
                        go(m, tok, L, P, 400, emit, size=size, rep=rep, practice=pn, names=nk)
                    except Exception:
                        emit(dict(error=traceback.format_exc()[-900:], job=[size, rep, pn, nk]))
                        print(traceback.format_exc(), flush=True)
                        torch.cuda.empty_cache()
            print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
