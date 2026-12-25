import os, sys, json, glob, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r1 import T

AT = ["city", "job", "instrument", "pet", "food", "guild"]


def crowd(rep, n):  # n taught, 200 never mentioned
    r = random.Random(9000 + rep)
    S = [
        a + b + c
        for a in "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev Pol Rus".split()
        for b in "aeiou"
        for c in ["dan", "lia", "mos", "ric", "seth", "vine"]
    ]
    A = [(f, k) for f in S for k in range(10)]
    r.shuffle(A)
    g = V["guild"][:]
    r.shuffle(g)
    return [
        dict(n=f"{f} {FAM[k]}", guild=g[k], **{a: r.choice(V[a]) for a in AT[:5]}) for f, k in A[: n + 200]
    ]


@torch.no_grad()
def feats(m, tok, X, N, L, how):  # last token, or mean over the tokens of the name
    out = [[] for _ in L]
    tok.padding_side = "left"
    m.eval()
    for k in range(0, len(X), 128):
        e = tok(X[k : k + 128], return_tensors="pt", padding=True, return_offsets_mapping=True)
        off = e.pop("offset_mapping")
        e = e.to(dev)
        with torch.autocast(dev, torch.float16):
            h = m.model(**e, output_hidden_states=True).hidden_states
        if how == "name":
            w = torch.zeros(off.shape[:2])
            for j, (x, n) in enumerate(zip(X[k : k + 128], N[k : k + 128])):
                a = x.index(n)
                w[j] = (
                    (off[j, :, 1] > a) & (off[j, :, 0] < a + len(n)) & (off[j, :, 1] > off[j, :, 0])
                ).float()
            w = (w / w.sum(1, keepdim=True)).to(dev)
        for i, l in enumerate(L):
            out[i].append((h[l].float() * w[..., None]).sum(1) if how == "name" else h[l][:, -1].float())
    tok.padding_side = "right"
    return [torch.cat(o) for o in out]


F_one = lambda i: torch.nn.functional.one_hot(i, 10).double() - 0.1


def auc(z, ok):
    t = z.gather(1, ok[:, None])
    return (((t > z).double().sum(1) + 0.5 * ((t == z).double().sum(1) - 1)) / 9).mean().item()


def solve(X, y, lam, kern, XT):  # returns predictions on each test matrix
    if kern:
        g = 1 / (2 * kern)
        K = torch.exp(-g * torch.cdist(X, X) ** 2)
        c = torch.linalg.solve(K + lam * torch.eye(len(X), device=dev, dtype=X.dtype), y)
        return [torch.exp(-g * torch.cdist(t, X) ** 2) @ c for t in XT]
    W = torch.linalg.solve(X.T @ X + lam * len(X) * torch.eye(X.shape[1], device=dev, dtype=X.dtype), X.T @ y)
    return [t @ W for t in XT]


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r23_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        nl = m.config.num_hidden_layers
        L = [nl // 4, 3 * nl // 4, nl]
        for rep in reps:
            reset(m, rep)
            s0 = save(m)
            t0 = time.time()
            fit(m, tok, T(others(rep, 600)), 6, 2e-4, rep)
            sP = save(m)
            print("practice %.0fs" % (time.time() - t0), flush=True)
            for n in (200, 1000):
                P = crowd(rep, n)
                nd = n // 5
                for fm, st, how in (
                    ("base_last", s0, "last"),
                    ("practised_last", sP, "last"),
                    ("base_name", s0, "name"),
                    ("practised_name", sP, "name"),
                ):
                    try:
                        put(m, st)
                        F = {
                            a: (
                                feats(
                                    m,
                                    tok,
                                    [t.format(n=q["n"], v="") for q in P[:n] for t in TR[a]],
                                    [q["n"] for q in P[:n] for t in TR[a]],
                                    L,
                                    how,
                                ),
                                feats(
                                    m,
                                    tok,
                                    [t.format(n=q["n"]) for q in P for t in TE[a]],
                                    [q["n"] for q in P for t in TE[a]],
                                    L,
                                    how,
                                ),
                            )
                            for a in AT
                        }
                        for li, l in enumerate(L):
                            for kern, lam in ((0, 1e-5), (0, 1e-4), (0, 1e-3), (1, 1e-3), (1, 1e-1)):
                                R = {}
                                for a in AT:
                                    X, Z = F[a][0][li].double(), F[a][1][li].double()
                                    mu, sd = Z[2 * n :].mean(0), Z[2 * n :].std(0) + 1e-6
                                    X, Z = (X - mu) / sd / X.shape[1] ** 0.5, (Z - mu) / sd / X.shape[
                                        1
                                    ] ** 0.5
                                    idx = torch.tensor([V[a].index(q[a]) for q in P], device=dev)
                                    y = F_one(idx[:n].repeat_interleave(4))
                                    ok = idx.repeat_interleave(2)
                                    bw = (
                                        torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 4
                                        if kern
                                        else 0
                                    )
                                    (zD,) = solve(X, y, lam, bw, [Z])
                                    (zR,) = solve(X[4 * nd :], y[4 * nd :], lam, bw, [Z])
                                    s = dict(D=slice(0, 2 * nd), K=slice(2 * nd, 2 * n), N=slice(2 * n, None))
                                    R[a] = {
                                        w: {
                                            k: [
                                                (z[i].argmax(1) == ok[i]).double().mean().item(),
                                                auc(z[i], ok[i]),
                                            ]
                                            for k, i in s.items()
                                        }
                                        for w, z in (("full", zD), ("deleted", zR))
                                    }
                                av = lambda w, k, i: sum(R[a][w][k][i] for a in AT[:5]) / 5
                                emit(
                                    dict(
                                        size=size,
                                        rep=rep,
                                        n=n,
                                        fm=fm,
                                        layer=l,
                                        lf=li,
                                        kern=kern,
                                        lam=lam,
                                        recall=av("full", "K", 0),
                                        del_after=av("deleted", "D", 0),
                                        del_auc=av("deleted", "D", 1),
                                        kept_after=av("deleted", "K", 0),
                                        rule_new=R["guild"]["full"]["N"][0],
                                        rule_new_after=R["guild"]["deleted"]["N"][0],
                                    )
                                )
                        del F
                        torch.cuda.empty_cache()
                    except Exception:
                        emit(dict(error=traceback.format_exc()[-900:], job=[size, rep, n, fm]))
                        print(traceback.format_exc(), flush=True)
            print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
