import os, sys, json, glob, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import V, TR, TE, FAM, dev
from transformers import AutoTokenizer, AutoModelForCausalLM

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
def feats(m, tok, X, L):
    out = [[] for _ in L]
    tok.padding_side = "left"
    for k in range(0, len(X), 128):
        e = tok(X[k : k + 128], return_tensors="pt", padding=True).to(dev)
        h = m(**e, output_hidden_states=True).hidden_states
        for i, l in enumerate(L):
            out[i].append(h[l][:, -1].float())
    return [torch.cat(o) for o in out]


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
    fo = open(f"{os.environ['OUT']}/r22_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size in json.loads(os.environ["CFG"]):
        c = [
            p
            for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
            if f"/{size}b" in p.lower() and "qwen2.5" in p.lower()
        ]
        p = os.path.dirname(sorted(c)[0])
        tok = AutoTokenizer.from_pretrained(p)
        m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float16).to(dev).model.eval()
        tok.pad_token = tok.pad_token or tok.eos_token
        nl = m.config.num_hidden_layers
        L = [nl // 4, nl // 2, 3 * nl // 4, nl]
        for rep in range(3):
            for n in (200, 1000, 3000):
                try:
                    t0 = time.time()
                    P = crowd(rep, n)
                    nd = n // 5
                    F = {
                        a: (
                            feats(m, tok, [t.format(n=q["n"], v="") for q in P[:n] for t in TR[a]], L),
                            feats(m, tok, [t.format(n=q["n"]) for q in P for t in TE[a]], L),
                        )
                        for a in AT
                    }
                    tf = time.time() - t0
                    for li, l in enumerate(L):
                        for kern in ([0, 1] if n <= 1000 else [0]):
                            for lam in ((1e-6, 1e-5, 1e-4, 1e-3) if not kern else (1e-3, 1e-1)):
                                R = {}
                                for a in AT:
                                    X, Z = F[a][0][li].double(), F[a][1][li].double()
                                    mu, sd = Z[2 * n :].mean(0), Z[2 * n :].std(0) + 1e-6
                                    X, Z = (X - mu) / sd / X.shape[1] ** 0.5, (Z - mu) / sd / X.shape[
                                        1
                                    ] ** 0.5
                                    idx = torch.tensor([V[a].index(q[a]) for q in P], device=dev)
                                    y = (
                                        torch.nn.functional.one_hot(idx[:n].repeat_interleave(4), 10).double()
                                        - 0.1
                                    )
                                    ok = idx.repeat_interleave(2)
                                    bw = 0
                                    if kern:
                                        bw = torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 4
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
                                    if a == "city" and not kern:
                                        G = X.T @ X - X[: 4 * nd].T @ X[: 4 * nd]
                                        b = X.T @ y - X[: 4 * nd].T @ y[: 4 * nd]
                                        t1 = time.time()
                                        W = torch.linalg.solve(
                                            G
                                            + lam
                                            * (4 * n - 4 * nd)
                                            * torch.eye(len(G), device=dev, dtype=G.dtype),
                                            b,
                                        )
                                        torch.cuda.synchronize()
                                        ms = 1000 * (time.time() - t1)
                                        gap = (Z @ W - zR).abs().max().item()
                                av = lambda w, k, i: sum(R[a][w][k][i] for a in AT[:5]) / 5
                                emit(
                                    dict(
                                        size=size,
                                        rep=rep,
                                        n=n,
                                        layer=l,
                                        lf=li,
                                        kern=kern,
                                        lam=lam,
                                        p=X.shape[1],
                                        recall=av("full", "K", 0),
                                        del_before=av("full", "D", 0),
                                        del_after=av("deleted", "D", 0),
                                        del_auc=av("deleted", "D", 1),
                                        kept_after=av("deleted", "K", 0),
                                        rule_new=R["guild"]["full"]["N"][0],
                                        rule_new_after=R["guild"]["deleted"]["N"][0],
                                        rule_del_after=R["guild"]["deleted"]["D"][0],
                                        ms=ms,
                                        gap=gap,
                                    )
                                )
                    print(size, rep, n, "ok %.0fs features %.0fs" % (time.time() - t0, tf), flush=True)
                    del F
                    torch.cuda.empty_cache()
                except Exception:
                    emit(dict(error=traceback.format_exc()[-900:], job=[size, rep, n]))
                    print(traceback.format_exc(), flush=True)
        del m
        torch.cuda.empty_cache()
