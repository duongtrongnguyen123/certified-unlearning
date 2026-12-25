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


def run(size, rep, emit, tok, m, N):  # same draws as r41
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
    for k in (5, 10, 50):
        ex = [(PT(h), " " + GU[box[c]] + ".") for c in cats if c not in gone for h in S[c][:k]]
        for lr in (5e-5, 1e-4, 2e-4, 5e-4):
            for n in (100, 300):
                reset(m, rep)
                steps_fit(m, tok, ex, n, lr, rep)
                p = pick(m, tok, [PT(h) for h, _ in te])
                emit(
                    dict(
                        size=size,
                        rep=rep,
                        k=k,
                        lr=lr,
                        steps=n,
                        alive=(p == yt)[al].double().mean().item(),
                        gone=(p == yt)[~al].double().mean().item(),
                    )
                )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r43_{os.environ['WID']}.jsonl", "a")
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
