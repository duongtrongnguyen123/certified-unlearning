"""Finding 81/82 set-ups answered by plain character n-grams of the question (no language model): 1-NN and ridge. Standard library + numpy only."""

import ast, random, re, sys, numpy as np, statistics as st

def module_values(path, names):
    """Evaluate the module-level assignments of the given names in a source file without importing it
    (the experiment modules need torch, which the laptop does not have)."""
    tree = ast.parse(open(path).read())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets)]
    ns = {}
    exec(compile(ast.Module(body=keep, type_ignores=[]), path, "exec"), ns)
    return ns


ns = module_values("analysis/lm_people.py", ("V", "TR", "TE"))
V, TR, TE = ns["V"], ns["TR"], ns["TE"]
FAM = "Varrick Osmond Thale Quenby Marlowe Iversen Dravec Holloway Peltier Zorin".split()
K = [0, 0, 1, 1, 2, 2, 5, 5, 10, 20]
IN, EN = "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev".split(), ["dan", "lia", "mos", "ric", "seth", "vine"]
RA = ["city", "job", "instrument", "pet", "food"]


def grams(s):
    s = "".join(f" {w} " for w in re.findall(r"\w+", s.lower()))
    return {s[i : i + n] for n in (2, 3, 4, 5) for i in range(len(s) - n + 1)}


def feat(A, B):
    G = [grams(x) for x in A]
    df = {}
    for g in G:
        for t in g:
            df[t] = df.get(t, 0) + 1
    ix = {t: i for i, t in enumerate(df)}
    idf = np.log((1 + len(A)) / (1 + np.array(list(df.values())))) + 1

    def M(L):
        X = np.zeros((len(L), len(ix)), dtype=np.float32)
        for r, g in enumerate(L):
            for t in g:
                if t in ix:
                    X[r, ix[t]] = idf[ix[t]]
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)

    return M(G), M([grams(x) for x in B])


def answer(tr, te, a):
    A = [t.format(n=p["n"], v="") for p in tr for t in TR[a]]
    y = np.array([V[a].index(p[a]) for p in tr for _ in TR[a]])
    X, Z = feat(A, [t.format(n=p["n"]) for p in te for t in TE[a]])
    ok = np.array([V[a].index(p[a]) for p in te for _ in TE[a]])
    k, q = X @ X.T, Z @ X.T
    c = np.linalg.solve(k + 0.1 * np.eye(len(k)), np.eye(10)[y] - 0.1)
    return (
        (y[q.argmax(1)] == ok).reshape(len(te), -1).mean(1),
        ((q @ c).argmax(1) == ok).reshape(len(te), -1).mean(1),
    )


def people(rep):
    r = random.Random(5000 + rep)
    S = [
        a + b + c
        for a in "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev Pol Rus".split()
        for b in "aeiou"
        for c in EN
    ]
    r.shuffle(S)
    gu = V["guild"][:]
    r.shuffle(gu)
    P = [
        dict(n=f"{S[i]} {FAM[i % 10]}", fam=i % 10, guild=gu[i % 10], **{a: r.choice(V[a]) for a in RA})
        for i in range(300)
    ]
    return P[:200], P[200:]


def world(rep, rule):
    r = random.Random(12000 + rep)
    A = [(a, b, c, f) for a in IN for b in "aeiou" for c in EN for f in range(10)]
    r.shuffle(A)
    g = V["guild"][:]
    r.shuffle(g)
    G = dict(family=lambda x: x[3], initial=lambda x: IN.index(x[0]), ending=lambda x: EN.index(x[2]))[rule]
    return [
        dict(n=f"{x[0]}{x[1]}{x[2]} {FAM[x[3]]}", grp=G(x), guild=g[G(x)], city=r.choice(V["city"]))
        for x in A[:400]
    ]


C = [{}, {}]
F = [[], [], [], []]
for rep in range(3):
    P, new = people(rep)
    ks = [K[(f + 3 * rep) % 10] for f in range(10)]
    cnt = [0] * 10
    kp, fg = [], []
    for p in P:
        (kp if cnt[p["fam"]] < ks[p["fam"]] else fg).append(p)
        cnt[p["fam"]] += 1
    R = answer(kp, new, "guild")
    for m in (0, 1):
        [C[m].setdefault(ks[p["fam"]], []).append(v) for p, v in zip(new, R[m])]
    a, b = answer(kp, kp, "city"), answer(kp, fg, "city")
    [F[i].append(float(x.mean())) for i, x in enumerate((*a, *b))]
for m, nm in enumerate(("1-NN", "ridge")):
    print(
        "F81 set-up, text",
        nm,
        {k: round(100 * float(np.mean(v)), 1) for k, v in sorted(C[m].items())},
        "city kept %.1f deleted %.1f" % (100 * st.mean(F[m]), 100 * st.mean(F[2 + m])),
    )
for rule in ("family", "initial", "ending"):
    o = [[], [], [], []]
    for rep in range(3):
        W = world(rep, rule)
        P, new = W[:200], W[200:]
        r = random.Random(rep)
        kp = [p for p in P if p["grp"] not in (0, 1) and r.random() < 0.5]
        R = answer(kp, new, "guild")
        al = np.array([p["grp"] not in (0, 1) for p in new])
        [
            o[i].append(float(x))
            for i, x in enumerate((R[0][al].mean(), R[1][al].mean(), R[0][~al].mean(), R[1][~al].mean()))
        ]
    print(
        "F82 set-up",
        rule,
        "text 1-NN %.1f ridge %.1f | deleted groups %.1f %.1f" % tuple(100 * st.mean(x) for x in o),
    )
