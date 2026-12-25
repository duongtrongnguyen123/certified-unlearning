import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import feats, solve
from r24 import AT
from r25 import EX, ES, FR, real2

FN60 = [
    a + b
    for a in "Var Osm Tha Quen Mar Iver Dra Holl Pel Zor".split()
    for b in ["rick", "ond", "enby", "lowe", "vec", "tier"]
]


def town(rep, n):  # n + 400 people, 60 family names, guild by family name, one city each
    r = random.Random(21000 + rep)
    A = [
        a + b + c + d
        for a in "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev Pol Rus".split()
        for b in "aeiou"
        for c in "bdklmnrstv"
        for d in ["an", "ia", "os", "ric", "eth", "ine"]
    ]
    S = set()
    while len(S) < n + 400:
        S.add((r.choice(A), r.randrange(60)))
    S = sorted(S)
    r.shuffle(S)
    g = [r.choice(V["guild"]) for _ in range(60)]
    return [dict(n=f"{f} {FN60[k]}", guild=g[k], city=r.choice(V["city"])) for f, k in S]


def knn(X, y, Q, ks):
    out = {k: [] for k in ks}
    Xn = X / X.norm(dim=1, keepdim=True)
    for i in range(0, len(Q), 500):
        q = Q[i : i + 500]
        s, j = (q / q.norm(dim=1, keepdim=True) @ Xn.T).topk(max(ks), 1)
        for k in ks:
            v = torch.zeros(len(q), 10, device=dev)
            w = (20 * s[:, :k]).softmax(1).float()
            v.scatter_add_(1, y[j[:, :k]], w)
            out[k].append(v.argmax(1))
    return {k: torch.cat(v) for k, v in out.items()}


def run(size, rep, emit, tok, m):
    PP = others(rep, 300) + real2(rep, 300)
    D = [
        (t.format(n=p["n"], v=""), " " + p[a] + ".")
        for p in PP
        for a in AT
        for t in TR[a] + EX[a] + [ES[a], FR[a]]
    ]
    reset(m, rep)
    fit(m, tok, D, 3, 2e-4, rep)
    L = [m.config.num_hidden_layers]
    f = lambda X: feats(m, tok, X, None, L, "last")[0]
    W = town(rep, 20000)
    new, P = W[:300], W[400:]
    ST = W[300:400]
    for a in ("city", "guild"):
        S = f([t.format(n=p["n"], v="") for p in ST for t in TR[a]])
        mu, sd = S.mean(0), S.std(0) + 1e-6
        z = lambda X: (X - mu) / sd / X.shape[1] ** 0.5
        t0 = time.time()
        XA = z(f([t.format(n=p["n"], v="") for p in P for t in TR[a]]))
        print(a, "features %.0fs" % (time.time() - t0), flush=True)
        lab = lambda ps, c: torch.tensor([V[a].index(p[a]) for p in ps for _ in range(c)], device=dev)
        yA = lab(P, 4)
        ZN = z(f([t.format(n=p["n"]) for p in new for t in TE[a]]))
        for n in (200, 1000, 3000, 10000, 20000):
            nd = n // 5
            te = P[nd : nd + min(500, n - nd)]
            fg = P[: min(200, nd)]
            ZK, ZD = (z(f([t.format(n=p["n"]) for p in ps for t in TE[a]])) for ps in (te, fg))
            Q = torch.cat([ZK, ZD, ZN])
            ok = torch.cat([lab(te, 2), lab(fg, 2), lab(new, 2)])
            c1, c2 = len(ZK), len(ZK) + len(ZD)
            for st, c in (("before", 0), ("after", 4 * nd)):
                X, y = XA[c : 4 * n], yA[c : 4 * n]
                R = {f"knn{k}": v for k, v in knn(X, y, Q, (1, 4, 16)).items()}
                if n <= 3000:
                    Xd = X.double()
                    bw = torch.cdist(Xd[:2000], Xd[:2000]).median().item() ** 2 / 4
                    R["ridge"] = solve(
                        Xd, torch.nn.functional.one_hot(y, 10).double() - 0.1, 1e-3, bw, [Q.double()]
                    )[0].argmax(1)
                    torch.cuda.empty_cache()
                for k, v in R.items():
                    h = (v == ok).double()
                    emit(
                        dict(
                            size=size,
                            rep=rep,
                            attr=a,
                            n=n,
                            st=st,
                            mem=k,
                            kept=h[:c1].mean().item(),
                            deleted=h[c1:c2].mean().item(),
                            never=h[c2:].mean().item(),
                        )
                    )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r32_{os.environ['WID']}.jsonl", "a")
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
