import os, sys, json, glob, csv, re, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import feats
from r24 import AT
from r25 import EX, ES, FR, real2

csv.field_size_limit(10**9)
S = dict(
    publisher=[
        "The book {n} was published by",
        "Question: Who is the publisher of {n}? Answer:",
        "The publishing house behind {n} is",
    ],
    year=[
        "The book {n} came out in the year",
        "Question: When was {n} published? Answer:",
        "The publication year of {n} is",
    ],
    pages=[
        "The number of pages of the book {n} is",
        "Question: How many pages does {n} have? Answer:",
        "The length of {n}, in pages, is",
    ],
)
Q = dict(
    publisher=dict(
        new=["Question: Which company brought out {n}? Answer:", "The company that printed {n} is called"],
        messy=[
            "I found {n} in a box at my grandmother's house and would like to order another copy. The company that made this book is"
        ],
    ),
    year=dict(
        new=["Question: In what year did {n} appear? Answer:", "Readers could buy {n} for the first time in"],
        messy=[
            "Somebody in our reading club brought {n} yesterday and we argued about how old this edition is. It is from the year"
        ],
    ),
    pages=dict(
        new=[
            "Question: How long is {n}? Answer, in pages:",
            "To finish {n}, you have to read this many pages:",
        ],
        messy=[
            "I want to take {n} on a short train ride, but maybe the book is too thick. Its page count is"
        ],
    ),
)


def books():
    f = [p for p in glob.glob("/kaggle/input/**/*.csv", recursive=True) if "book" in p.lower()][0]
    R = {}
    for r in csv.DictReader(open(f, encoding="utf-8", errors="ignore")):
        r = {(k or "").strip(): v for k, v in r.items()}
        t = " ".join((r.get("title") or "").split())
        y = re.findall(r"\d{4}", str(r.get("publication_date") or ""))
        if (
            3 <= len(t) <= 80
            and y
            and (r.get("publisher") or "").strip()
            and str(r.get("num_pages") or "").strip().isdigit()
        ):
            R.setdefault(
                t.lower(),
                dict(n=t, publisher=r["publisher"].strip(), year=y[0], pages=r["num_pages"].strip()),
            )
    return sorted(R.values(), key=lambda b: b["n"])


def short(t):
    u = re.sub(r"\s*\([^)]*\)", "", t).split(":")[0].strip()
    return u if len(u) >= 3 else t


def drop_word(t, r):
    w = t.split()
    k = r.randrange(len(w))
    return " ".join(w[:k] + w[k + 1 :]) if len(w) >= 3 else t


def drop_letter(t, r):
    k = [i for i, c in enumerate(t) if c.isalpha()]
    k = r.choice(k[1:] or k)
    return t[:k] + t[k + 1 :]


def run(size, rep, emit, tok, m):
    from sklearn.feature_extraction.text import TfidfVectorizer

    B = books()
    random.Random(rep).shuffle(B)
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
    N = 8000
    P, ST = B[:N], B[N : N + 200]
    r = random.Random(rep)
    low = [b["n"].lower() for b in P]
    allw = set(low)
    byl = sorted(range(N), key=lambda i: -len(low[i]))
    pool = [
        i for i in range(N) if short(P[i]["n"]).lower() != low[i] and short(P[i]["n"]).lower() not in allw
    ]
    cs = {}
    for i in range(N):
        cs.setdefault(short(P[i]["n"]).lower(), []).append(i)
    pool = [i for i in pool if len(cs[short(P[i]["n"]).lower()]) == 1][:400]
    gen = list(range(400))
    long3 = [i for i in range(N) if len(low[i].split()) >= 3][:400]
    forms = dict(
        full=(gen, lambda t: t),
        short=(pool, short),
        lower=(gen, str.lower),
        word=(long3, lambda t: drop_word(t, r)),
        letter=(gen, lambda t: drop_letter(t, r)),
    )
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    TV = vec.fit_transform(low)
    print("short pool", len(pool), flush=True)
    for a in S:
        f = lambda X: feats(m, tok, X, None, L, "last")[0]
        SS = f([t.format(n=b["n"]) for b in ST for t in S[a]])
        mu, sd = SS.mean(0), SS.std(0) + 1e-6
        z = lambda X: (lambda x: x / x.norm(dim=1, keepdim=True))((X - mu) / sd)
        X = z(f([t.format(n=b["n"]) for b in P for t in S[a]]))
        for nm, (ids, fn) in forms.items():
            said = [fn(P[i]["n"]) for i in ids]
            for q, ts in Q[a].items():
                tx = [t.format(n=x) for x in said for t in ts]
                ok = torch.tensor([i for i in ids for _ in ts])
                K = (z(f(tx)) @ X.T).view(len(tx), N, 3).amax(2).cpu()
                TF = torch.tensor((vec.transform([x.lower() for x in tx]) @ TV.T).toarray()).float()
                st = lambda x: (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True)
                lm = []
                for x in tx:
                    xl = x.lower()
                    lm.append(
                        next(
                            (
                                i
                                for i in byl
                                if low[i] in xl and re.search(r"(?<!\w)" + re.escape(low[i]) + r"(?!\w)", xl)
                            ),
                            -1,
                        )
                        if len(lm) < 200
                        else -2
                    )
                e = lambda g: (g == ok).double().mean().item()
                emit(
                    dict(
                        size=size,
                        rep=rep,
                        fact=a,
                        name=nm,
                        form=q,
                        n=len(tx),
                        key=e(K.argmax(1)),
                        tfidf=e(TF.argmax(1)),
                        both=e((st(K) + st(TF)).argmax(1)),
                        longest=sum(x == y for x, y in zip(lm[:200], ok[:200].tolist())) / min(200, len(tx)),
                    )
                )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r34_{os.environ['WID']}.jsonl", "a")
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
