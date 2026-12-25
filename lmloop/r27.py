import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import crowd, feats, solve
from r24 import AT, HARD, real
from r25 import EX, ES, FR, real2

OT = dict(
    code=[
        "The access code of {n} is",
        "Question: What is the access code of {n}? Answer:",
        "To open the door, {n} types",
        "{n} uses the secret code",
    ],
    word=[
        "The password of {n} is",
        "Question: Which password does {n} use? Answer:",
        "{n} logs in with the word",
        "The secret word of {n} is",
    ],
)
OE = dict(
    code=dict(
        test=["Question: Which code opens the door of {n}? Answer:", "The code that belongs to {n} is"],
        hard=[
            "We are standing in front of the building and only {n} knows how to get in. The code that this person always types is"
        ],
    ),
    word=dict(
        test=[
            "Question: What does {n} type to log in? Answer:",
            "The word that protects the account of {n} is",
        ],
        hard=[
            "The administrator has to reset the account of {n} after the holidays. The password this person had until now was"
        ],
    ),
)


def _pos(s, r):
    return 1 + r.randrange(max(1, len(s.split()[0]) - 2))


def d_drop(s, r):
    i = _pos(s, r)
    return s[:i] + s[i + 1 :]


def d_swap(s, r):
    i = _pos(s, r)
    return s[:i] + s[i + 1] + s[i] + s[i + 2 :]


def d_double(s, r):
    i = _pos(s, r)
    return s[:i] + s[i] + s[i:]


DMG = dict(
    clean=lambda s, r: s,
    drop=d_drop,
    swap=d_swap,
    lower=lambda s, r: s.lower(),
    last_first=lambda s, r: ", ".join(reversed(s.split())),
    double=d_double,
    capitals=lambda s, r: s.upper(),
)


def ed(a, b):  # edit distance with swaps
    D = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        D[i][0] = i
    for j in range(len(b) + 1):
        D[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                D[i][j] = min(D[i][j], D[i - 2][j - 2] + 1)
    return D[-1][-1]


def run(size, rep, emit, tok, m):
    PP = others(rep, 300) + real2(rep, 300)
    rd = random.Random(300 + rep)
    mix = ["drop", "swap", "lower", "last_first"]
    D = [
        (
            t.format(n=DMG[rd.choice(mix)](p["n"], rd) if rd.random() < 1 / 3 else p["n"], v=""),
            " " + p[a] + ".",
        )
        for p in PP
        for a in AT
        for t in TR[a] + EX[a] + [ES[a], FR[a]]
    ]
    reset(m, rep)
    fit(m, tok, D, 3, 2e-4, rep)
    L = [m.config.num_hidden_layers]
    f = lambda X: feats(m, tok, X, None, L, "last")[0].double()
    n, nd = 1000, 200
    P = crowd(rep, n)
    r = random.Random(rep)
    ST = P[n:]  # 200 strangers: first 100 scale the features, last 100 test "unknown"
    for kind, size_v in (("code", 10000), ("word", 2000)):
        val = torch.tensor([r.randrange(size_v) for _ in P], device=dev)
        g = torch.Generator(dev).manual_seed(5)
        C = (torch.randint(0, 2, (size_v, 256), device=dev, generator=g) * 2 - 1).double() / 16
        X = f([t.format(n=p["n"]) for p in P[:n] for t in OT[kind]])
        S = f([t.format(n=p["n"]) for p in ST[:100] for t in OT[kind]])
        mu, sd = S.mean(0), S.std(0) + 1e-6
        w = X.shape[1] ** 0.5
        z = lambda x: (x - mu) / sd / w
        X = z(X)
        Y = C[val[:n].repeat_interleave(4)]
        bw = torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 4
        rt = random.Random(500 + rep)
        NM = {k: [fn(p["n"], rt) for p in P[:n]] for k, fn in DMG.items()}
        if kind == "code":
            low = [p["n"].lower() for p in P[:n]]
            for k, v in NM.items():
                hit = 0
                for i in range(0, 200):
                    q0 = v[i].lower()
                    q0 = " ".join(reversed(q0.split(", "))) if ", " in q0 else q0
                    ds = [ed(q0, x) if abs(len(q0) - len(x)) < 3 else 9 for x in low]
                    mn = min(ds)
                    hit += ds[i] == mn and ds.count(mn) == 1
                emit(dict(lookup=k, rep=rep, size=size, right=hit / 200))
        q = {
            (form, nm): (z(f([t.format(n=x) for x in names_ for t in OE[kind][form]])), len(OE[kind][form]))
            for form in ("test", "hard")
            for nm, names_ in NM.items()
        }
        u = {
            form: z(f([t.format(n=p["n"]) for p in ST[100:] for t in OE[kind][form]]))
            for form in ("test", "hard")
        }
        for st, c in (("before", 0), ("after", 4 * nd)):
            keys = list(q)
            pr = solve(X[c:], Y[c:], 1e-3, bw, [q[k][0] for k in keys] + [u["test"], u["hard"]])
            un = dict(test=pr[-2], hard=pr[-1])
            for (form, nm), o in zip(keys, pr):
                k = q[(form, nm)][1]
                s = o @ C.T
                best = s.max(1)
                ok = best.indices == val[:n].repeat_interleave(k)
                co = best.values
                cu = (un[form] @ C.T).max(1).values
                sp = lambda a, b: (
                    (a[:, None] > b[None]).double().mean() + 0.5 * (a[:, None] == b[None]).double().mean()
                ).item()
                dl, kp = slice(0, k * nd), slice(k * nd, None)
                th = cu.quantile(0.95).item()  # answer only when more confident than 95% of the strangers
                emit(
                    dict(
                        size=size,
                        rep=rep,
                        kind=kind,
                        form=form,
                        names=nm,
                        st=st,
                        kept=ok[kp].double().mean().item(),
                        deleted=ok[dl].double().mean().item(),
                        auc_known=sp(co[kp], cu),
                        auc_deleted=sp(co[dl], cu),
                        conf_kept=co[kp].median().item(),
                        conf_unknown=cu.median().item(),
                        right_said=(ok & (co > th))[kp].double().mean().item(),
                        wrong_said=(~ok & (co > th))[kp].double().mean().item(),
                        deleted_said=(co > th)[dl].double().mean().item(),
                    )
                )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r27_{os.environ['WID']}.jsonl", "a")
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
