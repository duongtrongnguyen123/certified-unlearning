import os, sys, json, glob, re, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r23 import feats
from r10 import steps_fit
from r37 import CAND
from items import GU
from sklearn.feature_extraction.text import TfidfVectorizer

CATS = [
    "POLITICS",
    "TRAVEL",
    "FOOD & DRINK",
    "SPORTS",
    "BUSINESS",
    "SCIENCE",
    "RELIGION",
    "CRIME",
    "PARENTING",
    "WEDDINGS",
]


def news():
    f = [p for p in glob.glob("/kaggle/input/**/*.json", recursive=True) if "news" in p.lower()][0]
    D = {c: [] for c in CATS}
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        h = " ".join(r["headline"].split())
        if r["category"] in D and 25 <= len(h) <= 140:
            D[r["category"]].append(h)
    return {c: sorted(set(v)) for c, v in D.items()}


def pick(m, tok, Q):
    with torch.no_grad():
        m.eval()
        PR, AN = [q for q in Q for _ in GU], [" " + g for _ in Q for g in GU]
        return (
            (-torch.cat([nll(m, tok, PR[k : k + 80], AN[k : k + 80])[1] for k in range(0, len(PR), 80)]))
            .view(-1, 10)
            .argmax(1)
            .cpu()
        )


PT = lambda h: f"Headline: {h}\nFolder:"


def run(size, rep, emit, tok, m, N):
    r = random.Random(61000 + rep)
    g = GU[:]
    r.shuffle(g)
    cats = CATS[:]
    r.shuffle(cats)
    gone = cats[:2]
    S = {c: r.sample(N[c], 90) for c in cats}
    box = {c: GU.index(g[i]) for i, c in enumerate(cats)}
    te = [(h, c) for c in cats for h in S[c][50:]]
    yt = torch.tensor([box[c] for _, c in te])
    al = torch.tensor([c not in gone for _, c in te])
    l = [3 * m.config.num_hidden_layers // 4]
    out = lambda nm, k, p, **kw: emit(
        dict(
            size=size,
            rep=rep,
            m=nm,
            k=k,
            alive=(p == yt)[al].double().mean().item(),
            gone=(p == yt)[~al].double().mean().item(),
            **kw,
        )
    )
    I = lambda n: 0.01 * torch.eye(n, device=dev, dtype=torch.float64)
    for k in (2, 5, 10, 50):
        tr = [(h, c) for c in cats if c not in gone for h in S[c][:k]]
        A, B = [h for h, _ in tr], [h for h, _ in te]
        y = torch.nn.functional.one_hot(torch.tensor([box[c] for _, c in tr], device=dev), 10).double() - 0.1
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
        d = lambda M: torch.tensor(M.toarray(), device=dev, dtype=torch.float64)
        XL = d(vec.fit_transform([a.lower() for a in A]))
        L, LT = XL @ XL.T, d(vec.transform([b.lower() for b in B])) @ XL.T
        X, Z = (feats(m, tok, q, q, l, "name")[0].double() for q in (A, B))
        mu, sd = X.mean(0), X.std(0) + 1e-6
        X, Z = (X - mu) / sd / X.shape[1] ** 0.5, (Z - mu) / sd / X.shape[1] ** 0.5
        bw = torch.cdist(X, X).median().item() ** 2 / 2
        M, MT = torch.exp(-torch.cdist(X, X) ** 2 / bw), torch.exp(-torch.cdist(Z, X) ** 2 / bw)
        fold = torch.arange(len(A), device=dev) % k % 4

        def loo(c):
            K = ((1 - c[0]) * M + c[0] * L).clamp(min=0) ** c[1]
            h = 0
            for f in range(min(4, k)):
                a, b = (fold != f).nonzero()[:, 0], (fold == f).nonzero()[:, 0]
                h += (
                    (
                        (K[b][:, a] @ torch.linalg.solve(K[a][:, a] + I(len(a)), y[a])).argmax(1)
                        == y[b].argmax(1)
                    )
                    .sum()
                    .item()
                )
            return h

        def ans(c):
            K = ((1 - c[0]) * M + c[0] * L).clamp(min=0) ** c[1]
            return (
                ((((1 - c[0]) * MT + c[0] * LT).clamp(min=0) ** c[1]) @ torch.linalg.solve(K + I(len(K)), y))
                .argmax(1)
                .cpu()
            )

        sc = [loo(c) for c in CAND]
        best = lambda W: max(W, key=lambda i: (sc[i], -i))
        a = best(range(len(CAND)))
        out("recipe", k, ans(CAND[a]), choice=CAND[a])
        out("letters", k, ans(CAND[best([i for i, c in enumerate(CAND) if c[0] == 1])]))
        out("meaning", k, ans(CAND[best([i for i, c in enumerate(CAND) if c[0] == 0])]))
        if size == "1.5" and rep < 3:
            ex = [(PT(h), " " + GU[box[c]] + ".") for h, c in tr]
            reset(m, rep)
            steps_fit(m, tok, ex, 300, 2e-4, rep)
            out("retrained", k, pick(m, tok, [PT(h) for h in B]))
            if k in (10, 50):
                al_ = [(PT(h), " " + GU[box[c]] + ".") for c in cats for h in S[c][:k]]
                reset(m, rep)
                steps_fit(m, tok, al_, 300, 2e-4, rep)
                steps_fit(m, tok, ex, 60, 1e-4, 9 + rep)
                out("fine-tuned", k, pick(m, tok, [PT(h) for h in B]))
            reset(m, 0)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r41_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    N = news()
    print({c: len(v) for c, v in N.items()}, flush=True)
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        reset(m, 0)
        for rep in reps:
            t0 = time.time()
            try:
                run(size, rep, emit, tok, m, N)
                print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=[size, rep]))
                print(traceback.format_exc(), flush=True)
