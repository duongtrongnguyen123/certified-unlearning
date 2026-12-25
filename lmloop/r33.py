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


def run(size, rep, emit, tok, m):
    B = books()
    random.Random(rep).shuffle(B)
    print("books", len(B), B[:2], flush=True)
    PP = others(rep, 300) + real2(rep, 300)
    D = [
        (t.format(n=p["n"], v=""), " " + p[a] + ".")
        for p in PP
        for a in AT
        for t in TR[a] + EX[a] + [ES[a], FR[a]]
    ]
    reset(m, rep)
    s0 = save(m)
    fit(m, tok, D, 3, 2e-4, rep)
    sP = save(m)
    L = [m.config.num_hidden_layers // 4 * 3, m.config.num_hidden_layers]
    N = min(8000, len(B) - 200)
    P, ST = B[:N], B[N : N + 200]
    low = [b["n"].lower() for b in P]
    for key, s in (("public", s0), ("practised", sP)):
        put(m, s)
        for a in S:
            f = lambda X: feats(m, tok, X, None, L, "last")
            SS = f([t.format(n=b["n"]) for b in ST for t in S[a]])
            XA = f([t.format(n=b["n"]) for b in P for t in S[a]])
            for li, l in enumerate(L):
                mu, sd = SS[li].mean(0), SS[li].std(0) + 1e-6
                z = lambda X: (lambda x: x / x.norm(dim=1, keepdim=True))((X - mu) / sd)
                X = z(XA[li])
                own = torch.arange(N, device=dev).repeat_interleave(3)
                for n in (1000, N):
                    nd = n // 5
                    te = list(range(nd, nd + 400))
                    fg = list(range(min(nd, 400)))
                    for form, ts in Q[a].items():
                        q = lambda ids: z(f([t.format(n=P[i]["n"]) for i in ids for t in ts])[li])
                        c = len(ts)
                        near = lambda qq, lo: own[lo * 3 + (qq @ X[lo * 3 : n * 3].T).argmax(1)].tolist()
                        ids = [i for i in te for _ in ts]
                        idf = [i for i in fg for _ in ts]
                        g0, g1, d1 = near(q(te), 0), near(q(te), nd), near(q(fg), nd)
                        val = lambda g, i: sum(P[x][a] == P[y][a] for x, y in zip(g, i)) / len(i)
                        emit(
                            dict(
                                size=size,
                                rep=rep,
                                key=key,
                                fact=a,
                                lf=li,
                                n=n,
                                form=form,
                                found=sum(x == y for x, y in zip(g0, ids)) / len(ids),
                                value=val(g0, ids),
                                found_after=sum(x == y for x, y in zip(g1, ids)) / len(ids),
                                value_after=val(g1, ids),
                                deleted_value=val(d1, idf),
                            )
                        )
    for n in (1000, N):
        emit(
            dict(
                size=size,
                rep=rep,
                lookup=1,
                n=n,
                contained=sum(
                    sum(low[i] in (" i found " + low[j] + " in a box ") for i in range(n)) == 1
                    for j in range(200)
                )
                / 200,
            )
        )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r33_{os.environ['WID']}.jsonl", "a")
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
