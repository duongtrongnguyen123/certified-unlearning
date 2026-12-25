import os, sys, re, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r23 import feats
from r24 import HARD, VI, real
from r29 import world_
from items import world, ST, SE, GU, KS
from sklearn.feature_extraction.text import TfidfVectorizer

INST = "You read one question or unfinished sentence and copy the specific entry it is about: the name or word that would be different if somebody asked the same thing about another entry. Never copy general nouns such as card, box, person, shelf or code. Answer with the copied text only."
EXA = [
    ("The capital city where Oskar Lindgren spent his childhood is", "Oskar Lindgren"),
    ("Question: On which shelf is the label that reads violin? Answer:", "violin"),
    (
        "We talked about Mrs. Amara Boateng for an hour and nobody could remember her shoe size, which is",
        "Amara Boateng",
    ),
    ("The sticker with granite was put on the drawer named", "granite"),
]


def prompt(tok, q):
    return tok.apply_chat_template(
        [dict(role="system", content=INST)]
        + [z for a, b in EXA for z in (dict(role="user", content=a), dict(role="assistant", content=b))]
        + [dict(role="user", content=q)],
        tokenize=False,
        add_generation_prompt=True,
    )


CACHE, STAT = {}, {}


def spot(m, tok, Q, N):  # returns the span named by the model, or the whole question
    todo = [q for q in dict.fromkeys(Q) if q not in CACHE]
    if todo:
        for q, g in zip(todo, greedy(m, tok, [prompt(tok, q) for q in todo], n=14)):
            c = g.strip().split("\n")[0].strip().strip(".\"'")
            CACHE[q] = c if c and c in q else q
    return [CACHE[q] for q in Q]


def kernels(
    m, tok, A, NA, QS
):  # A stored questions with names NA; QS list of (questions, names); returns {kernel: (K, [K_q])}
    l = [3 * m.config.num_hidden_layers // 4]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    XL = vec.fit_transform([a.lower() for a in A])
    d = lambda M: torch.tensor(M.toarray(), device=dev, dtype=torch.float64)
    XL_ = d(XL)
    O = dict(letters=(XL_ @ XL_.T, [d(vec.transform([q.lower() for q in Q])) @ XL_.T for Q, _ in QS]))
    for nm in ("meaning", "whole"):
        f = lambda X, N: feats(m, tok, X, N if nm == "meaning" else X, l, "name")[0].double()
        X = f(A, NA)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        z = lambda x: (x - mu) / sd / X.shape[1] ** 0.5
        X = z(X)
        bw = torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 2
        k = lambda a: torch.exp(-torch.cdist(a, X) ** 2 / bw)
        O[nm] = (k(X), [k(z(f(*q))) for q in QS])
    for nm in ("meaning", "whole"):
        O["letters+" + nm] = (
            (O["letters"][0] + O[nm][0]) / 2,
            [(a + b) / 2 for a, b in zip(O["letters"][1], O[nm][1])],
        )
    return O


CAND = [(w, g) for w in (0, 0.25, 0.5, 0.75, 1) for g in (1, 4)]
mixk = lambda O, c, q=None: (lambda a, b: ((1 - c[0]) * a + c[0] * b).clamp(min=0) ** c[1])(
    *((O["meaning"][0], O["letters"][0]) if q is None else (O["meaning"][1][q], O["letters"][1][q]))
)


def choose(O, y, ent, phr, sel):  # only rows in sel are used
    id_ = sel.nonzero()[:, 0]
    best = (-1, None)
    lab = y[id_].argmax(1)
    E_ = ent[id_] % 4
    H_ = phr[id_]
    for c in CAND:
        K = mixk(O, c)[id_][:, id_]
        sc = 0
        for grp in (E_, H_):
            h = 0
            for f in range(4):
                a, b = (grp != f).nonzero()[:, 0], (grp == f).nonzero()[:, 0]
                if len(a) and len(b):
                    h += (
                        (
                            (
                                K[b][:, a]
                                @ torch.linalg.solve(
                                    K[a][:, a] + 0.01 * torch.eye(len(a), device=dev, dtype=K.dtype),
                                    y[id_][a],
                                )
                            ).argmax(1)
                            == lab[b]
                        )
                        .double()
                        .sum()
                        .item()
                    )
            sc += h / len(id_)
        if sc > best[0] + 1e-9:
            best = (sc, c)
    return best[1]


def task(m, tok, P, keep, tps, a, val, QS):
    r = random.Random(1)
    e_ = list(range(len(P)))
    r.shuffle(e_)
    O = kernels(
        m,
        tok,
        [t.format(n=p["n"], v="") for p in P for t in tps],
        [p["n"] for p in P for _ in tps],
        [([t.format(n=p["n"]) for p in ps for t in ts], [p["n"] for p in ps for _ in ts]) for ps, ts in QS],
    )
    y = (
        torch.nn.functional.one_hot(
            torch.tensor([val.index(p[a]) for p in P for _ in tps], device=dev), 10
        ).double()
        - 0.1
    )
    ent = torch.tensor(e_, device=dev).repeat_interleave(len(tps))
    phr = torch.arange(len(tps), device=dev).repeat(len(P))
    sel = torch.tensor(keep, device=dev).repeat_interleave(len(tps))
    id_ = sel.nonzero()[:, 0]
    old, new = choose(O, y, ent, phr, torch.ones_like(sel)), choose(O, y, ent, phr, sel)
    R, G = {}, {}
    for c in CAND:
        K = mixk(O, c)[id_][:, id_]
        W = torch.linalg.solve(K + 0.01 * torch.eye(len(K), device=dev, dtype=K.dtype), y[id_])
        G[c] = [(mixk(O, c, q)[:, id_] @ W).argmax(1) for q in range(len(QS))]
        R[c] = [
            (g == torch.tensor([val.index(p[a]) for p in ps for _ in ts], device=dev))
            .double()
            .view(len(ps), -1)
            .mean(1)
            .cpu()
            for g, (ps, ts) in zip(G[c], QS)
        ]
    return R, old, new, [(u != v).double().mean().item() for u, v in zip(G[old], G[new])]


# scaling and letter statistics in kernels() come from all stored rows here; exactness needs them from kept rows, so kernels are built on kept rows only when keep is not all: see run()
def both(m, tok, P, keep, *k):
    R0, old, _, _ = task(m, tok, P, [True] * len(P), *k)
    kp = [p for p, q in zip(P, keep) if q]
    R, _, new, _ = task(m, tok, kp, [True] * len(kp), *k)
    return R, old, new


MODE = "given"
_k = kernels


def kernels(m, tok, A, NA, QS):
    if MODE == "given":
        return _k(m, tok, A, NA, QS)
    return _k(m, tok, A, spot(m, tok, A, NA), [(q, spot(m, tok, q, n)) for q, n in QS])


def run_(size, rep, emit, tok, m):
    P, new = world(rep)
    R, o, n = both(m, tok, P, [p["keep"] for p in P], ST, "box", GU, [(new, SE)])
    nv = lambda a: {
        str(q): a[torch.tensor([p["k"] == q for p in new])].mean().item() for q in sorted(set(KS))
    }
    emit(
        dict(
            size=size,
            rep=rep,
            task="A",
            old=o,
            new=n,
            sel=nv(R[n][0]),
            stale=nv(R[o][0]),
            all={str(c): [R[c][0].mean().item()] for c in CAND},
        )
    )
    for rule in ("family", "initial", "ending"):
        W = world_(rep, rule)
        P, new = W[:200], W[200:]
        r = random.Random(rep)
        kq = [p["grp"] not in (0, 1) and r.random() < 0.5 for p in P]
        al = torch.tensor([p["grp"] not in (0, 1) for p in new])
        R, o, n = both(
            m,
            tok,
            P,
            kq,
            TR["guild"],
            "guild",
            V["guild"],
            [(new, TE["guild"]), (new, [HARD["guild"]]), (new, [VI["guild"]])],
        )
        emit(
            dict(
                size=size,
                rep=rep,
                task="B " + rule,
                old=o,
                new=n,
                sel=[x[al].mean().item() for x in R[n]],
                stale=[x[al].mean().item() for x in R[o]],
                gone=max(x[~al].mean().item() for x in R[n]),
                all={str(c): [x[al].mean().item() for x in R[c]] for c in CAND},
            )
        )
    P = real(rep, 400)
    fg = P[:80]
    kp = P[80:]
    R, o, n = both(
        m,
        tok,
        P,
        [False] * 80 + [True] * 320,
        TR["city"],
        "city",
        V["city"],
        [(kp, TE["city"]), (kp, [HARD["city"]]), (kp, [VI["city"]]), (fg, TE["city"])],
    )
    emit(
        dict(
            size=size,
            rep=rep,
            task="C",
            old=o,
            new=n,
            sel=[x.mean().item() for x in R[n]],
            stale=[x.mean().item() for x in R[o]],
            all={str(c): [x.mean().item() for x in R[c]] for c in CAND},
        )
    )


def run(size, rep, emit, tok, m):
    global MODE
    CACHE.clear()
    sets = dict(
        A=[(t.format(n=p["n"], v=""), p["n"]) for p in world(rep)[1] for t in SE],
        A_stored=[(t.format(n=p["n"], v=""), p["n"]) for p in world(rep)[0] for t in ST],
    )
    for f, ts in (
        ("new", TE["city"]),
        ("messy", [HARD["city"]]),
        ("viet", [VI["city"]]),
        ("stored", TR["city"]),
    ):
        sets["C_" + f] = [(t.format(n=p["n"], v=""), p["n"]) for p in real(rep, 400) for t in ts]
    for f, ts in (("new", TE["guild"]), ("messy", [HARD["guild"]]), ("viet", [VI["guild"]])):
        sets["B_" + f] = [(t.format(n=p["n"], v=""), p["n"]) for p in world_(rep, "family")[200:] for t in ts]
    for k, v in sets.items():
        g = spot(m, tok, [q for q, _ in v], None)
        emit(
            dict(
                size=size,
                rep=rep,
                spot=k,
                exact=sum(a == b for a, (_, b) in zip(g, v)) / len(v),
                contains=sum(b in a and a != q for a, (q, b) in zip(g, v)) / len(v),
                example=[g[0], v[0][1]],
            )
        )
    for MODE in ("given", "found"):
        run_(size, rep, lambda r, M=MODE: emit(dict(r, mode=M)), tok, m)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r39_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        reset(m, 0)
        for rep in reps:
            t0 = time.time()
            try:
                run(size, rep, emit, tok, m)
                print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=[size, rep]))
                print(traceback.format_exc(), flush=True)
        del m
        torch.cuda.empty_cache()
