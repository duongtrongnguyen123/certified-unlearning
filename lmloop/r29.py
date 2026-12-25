import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import feats, solve
from r24 import AT
from r25 import EX, ES, FR, real2
from r4 import logits10

IN, EN = "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev".split(), ["dan", "lia", "mos", "ric", "seth", "vine"]


def world_(rep, rule):
    r = random.Random(12000 + rep)
    A = [(a, b, c, f) for a in IN for b in "aeiou" for c in EN for f in range(10)]
    r.shuffle(A)
    g = V["guild"][:]
    r.shuffle(g)
    grp = dict(
        family=lambda x: x[3],
        initial=lambda x: IN.index(x[0]),
        ending=lambda x: EN.index(x[2]),
        random=lambda x: r.randrange(10),
    )[rule]
    return [
        dict(
            n=f"{x[0]}{x[1]}{x[2]} {FAM[x[3]]}",
            grp=(q := grp(x)),
            guild=g[q],
            **{a: r.choice(V[a]) for a in AT[:5]},
        )
        for x in A[:400]
    ]


def run(size, rep, emit, tok, m):
    PP = others(rep, 300) + real2(rep, 300)
    D = [
        (t.format(n=p["n"], v=""), " " + p[a] + ".")
        for p in PP
        for a in AT
        for t in TR[a] + EX[a] + [ES[a], FR[a]]
    ]
    reset(m, rep)
    s0 = save(m)
    fit(m, tok, D, 3, 2e-4, rep)
    sP = save(m)
    L = [m.config.num_hidden_layers]
    f = lambda X: feats(m, tok, X, None, L, "last")[0].double()
    ST = others(rep + 50, 60)
    S = f([t.format(n=p["n"], v="") for p in ST for a in AT for t in TR[a]])
    mu, sd = S.mean(0), S.std(0) + 1e-6
    z = lambda X: (X - mu) / sd / X.shape[1] ** 0.5
    for rule in ("family", "initial", "ending", "random"):
        W = world_(rep, rule)
        P, new = W[:200], W[200:]
        r = random.Random(rep)
        gone = {0, 1}
        kp = [p for p in P if p["grp"] not in gone and r.random() < 0.5]
        fg = [p for p in P if p not in kp]
        alive = torch.tensor([p["grp"] not in gone for p in new])
        tg = torch.tensor([V["guild"].index(p["guild"]) for p in new])

        def out(nm, hit, ka, da):
            hit = hit.view(len(new), -1).double().mean(1).cpu()
            emit(
                dict(
                    size=size,
                    rep=rep,
                    rule=rule,
                    m=nm,
                    alive=hit[alive].mean().item(),
                    gone=hit[~alive].mean().item(),
                    kept=ka,
                    deleted=da,
                    n_kept=len(kp),
                )
            )

        for nm, tr in (("memory_all", P), ("memory_after", kp)):
            put(m, sP)
            acc = {}
            for a in ("guild", "city"):
                X = z(f([t.format(n=p["n"], v="") for p in tr for t in TR[a]]))
                y = (
                    torch.nn.functional.one_hot(
                        torch.tensor([V[a].index(p[a]) for p in tr for _ in TR[a]], device=dev), 10
                    ).double()
                    - 0.1
                )
                bw = torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 4
                pr = solve(
                    X,
                    y,
                    1e-3,
                    bw,
                    [z(f([t.format(n=p["n"]) for p in ps for t in TE[a]])) for ps in (new, kp, fg)],
                )
                acc[a] = [w.argmax(1).cpu() for w in pr]
            h = lambda w, ps, a: (w == torch.tensor([V[a].index(p[a]) for p in ps for _ in TE[a]]))
            out(
                nm,
                h(acc["guild"][0], new, "guild"),
                h(acc["city"][1], kp, "city").double().mean().item(),
                h(acc["city"][2], fg, "city").double().mean().item(),
            )
        for nm, s, lr in (("retrain_public", s0, 2e-4), ("retrain_practised", sP, 2e-4)):
            put(m, s)
            fit(
                m,
                tok,
                [(t.format(n=p["n"], v=""), " " + p[a] + ".") for p in kp for a in AT for t in TR[a]],
                EP,
                lr,
                100 + rep,
            )
            q = lambda ps, a: (
                logits10(m, tok, [(t.format(n=p["n"]), a) for p in ps for t in TE[a]]).argmax(1).cpu()
                == torch.tensor([V[a].index(p[a]) for p in ps for _ in TE[a]])
            )
            out(
                nm,
                q(new, "guild"),
                q(kp, "city").double().mean().item(),
                q(fg, "city").double().mean().item(),
            )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r29_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        for rep in reps:
            t0 = time.time()
            try:
                run(size, rep, emit, tok, m)
                print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=[size, rep]))
                print(traceback.format_exc(), flush=True)
