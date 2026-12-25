import os, sys, re, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r23 import feats
from r24 import HARD, VI, real
from r29 import world_
from items import world, ST, SE, GU, KS
from sklearn.feature_extraction.text import TfidfVectorizer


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


def answers(
    m, tok, tr, tps, a, val, QS
):  # QS: list of (people, phrasings); returns {kernel: [hit per person]}
    O = kernels(
        m,
        tok,
        [t.format(n=p["n"], v="") for p in tr for t in tps],
        [p["n"] for p in tr for _ in tps],
        [([t.format(n=p["n"]) for p in ps for t in ts], [p["n"] for p in ps for _ in ts]) for ps, ts in QS],
    )
    y = (
        torch.nn.functional.one_hot(
            torch.tensor([val.index(p[a]) for p in tr for _ in tps], device=dev), 10
        ).double()
        - 0.1
    )
    R = {}
    for k, (K, q) in O.items():
        c = torch.linalg.solve(K + 0.01 * torch.eye(len(K), device=dev, dtype=K.dtype), y)
        R[k] = [
            ((x @ c).argmax(1) == torch.tensor([val.index(p[a]) for p in ps for _ in ts], device=dev))
            .double()
            .view(len(ps), -1)
            .mean(1)
            .cpu()
            for x, (ps, ts) in zip(q, QS)
        ]
    return R


def run(size, rep, emit, tok, m):
    P, new = world(rep)
    kp, fg = [p for p in P if p["keep"]], [p for p in P if not p["keep"]]
    for k, (a, b, c) in answers(m, tok, kp, ST, "box", GU, [(new, SE), (kp, SE), (fg, SE)]).items():
        emit(
            dict(
                size=size,
                rep=rep,
                task="A",
                kern=k,
                never={
                    str(q): a[torch.tensor([p["k"] == q for p in new])].mean().item() for q in sorted(set(KS))
                },
                kept=b.mean().item(),
            )
        )
    for rule in ("family", "initial", "ending"):
        W = world_(rep, rule)
        P, new = W[:200], W[200:]
        r = random.Random(rep)
        kp = [p for p in P if p["grp"] not in (0, 1) and r.random() < 0.5]
        al = torch.tensor([p["grp"] not in (0, 1) for p in new])
        for form, ts in (("new", TE["guild"]), ("messy", [HARD["guild"]]), ("viet", [VI["guild"]])):
            for k, (a,) in answers(m, tok, kp, TR["guild"], "guild", V["guild"], [(new, ts)]).items():
                emit(
                    dict(
                        size=size,
                        rep=rep,
                        task="B",
                        rule=rule,
                        form=form,
                        kern=k,
                        alive=a[al].mean().item(),
                        gone=a[~al].mean().item(),
                    )
                )
    P = real(rep, 400)
    fg, kp = P[:80], P[80:]
    for form, ts in (("new", TE["city"]), ("messy", [HARD["city"]]), ("viet", [VI["city"]])):
        for k, (a, b) in answers(m, tok, kp, TR["city"], "city", V["city"], [(kp, ts), (fg, ts)]).items():
            emit(
                dict(
                    size=size,
                    rep=rep,
                    task="C",
                    form=form,
                    kern=k,
                    kept=a.mean().item(),
                    deleted=b.mean().item(),
                )
            )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r36_{os.environ['WID']}.jsonl", "a")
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
