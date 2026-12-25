import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, K as KS
from r18 import others
from r23 import feats, solve
from r24 import AT, HARD
from r25 import EX, ES, FR, real2


def run(size, rep, pr, emit, tok, m):
    PP = others(rep, 300) + real2(rep, 300)
    at = AT if pr == "varied" else AT[:3]
    D = [
        (t.format(n=p["n"], v=""), " " + p[a] + ".")
        for p in PP
        for a in at
        for t in TR[a] + EX[a] + [ES[a], FR[a]]
    ]
    reset(m, rep)
    fit(m, tok, D, 3 if pr == "varied" else 6, 2e-4, rep)
    L = [m.config.num_hidden_layers]
    f = lambda X: feats(m, tok, X, None, L, "last")[0].double()
    P, new = people(rep)
    ks = [KS[(i + 3 * rep) % 10] for i in range(10)]
    cnt = [0] * 10
    keep = []
    for p in P:
        keep.append(cnt[p["fam"]] < ks[p["fam"]])
        cnt[p["fam"]] += 1
    kp, fg = [p for p, k in zip(P, keep) if k], [p for p, k in zip(P, keep) if not k]
    ST = others(rep + 50, 60)
    S = f([t.format(n=p["n"], v="") for p in ST for a in AT for t in TR[a]])
    mu, sd = S.mean(0), S.std(0) + 1e-6
    z = lambda X: (X - mu) / sd / X.shape[1] ** 0.5
    for form, tp in (("test", TE), ("hard", {a: [HARD[a]] for a in AT})):
        Z = {a: [z(f([t.format(n=p["n"]) for p in ps for t in tp[a]])) for ps in (kp, fg, new)] for a in AT}
        for st, ps in (("before", P), ("after", kp)):
            o = {}
            for a in AT:
                X = z(f([t.format(n=p["n"], v="") for p in ps for t in TR[a]]))
                y = (
                    torch.nn.functional.one_hot(
                        torch.tensor([V[a].index(p[a]) for p in ps for _ in TR[a]], device=dev), 10
                    ).double()
                    - 0.1
                )
                q = X[torch.randperm(len(X), generator=torch.Generator().manual_seed(0))[:2000].to(dev)]
                bw = torch.cdist(q, q).median().item() ** 2 / 4
                pr_ = solve(X, y, 1e-3, bw, Z[a])
                o[a] = [
                    (
                        w.argmax(1).view(len(g), -1)
                        == torch.tensor([V[a].index(p[a]) for p in g], device=dev)[:, None]
                    )
                    .double()
                    .mean(1)
                    for w, g in zip(pr_, (kp, fg, new))
                ]
            fm = torch.tensor([p["fam"] for p in new], device=dev)
            av = lambda i: sum(o[a][i].mean().item() for a in AT[:5]) / 5
            emit(
                dict(
                    size=size,
                    rep=rep,
                    practice=pr,
                    form=form,
                    st=st,
                    k=ks,
                    rule=[o["guild"][2][fm == i].mean().item() for i in range(10)],
                    kept=av(0),
                    deleted=av(1),
                    n_kept=len(kp),
                )
            )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r28_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, rep, pr in json.loads(os.environ["CFG"]):
        t0 = time.time()
        try:
            tok, m = (tok, m) if "m" in dir() and cur == size else load(size)
            cur = size
            run(size, rep, pr, emit, tok, m)
            print(size, rep, pr, "ok %.0fs" % (time.time() - t0), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-900:], job=[size, rep, pr]))
            print(traceback.format_exc(), flush=True)
