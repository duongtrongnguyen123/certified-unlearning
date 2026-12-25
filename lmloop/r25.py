import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import crowd, feats, auc, solve
from r24 import AT, FORM, real, go

EX = dict(
    city=[
        "Do you know where {n} moved to? Yes, to{v}",
        "The letter for {n} must be sent to{v}",
        "People say that {n} never wants to leave{v}",
    ],
    job=[
        "{n} had a long day at work, because being a{v}",
        "Ask {n} for help, a trained{v}",
        "On the form, {n} wrote as occupation:{v}",
    ],
    instrument=[
        "{n} practises every evening on the{v}",
        "For the birthday, {n} got a new{v}",
        "Nobody in town is better than {n} on the{v}",
    ],
    pet=[
        "{n} bought food for the{v}",
        "In the photo, {n} is holding a{v}",
        "The neighbours of {n} complain about the{v}",
    ],
    food=[
        "{n} could eat every day the same thing:{v}",
        "At the restaurant, {n} asks for{v}",
        "The smell in the kitchen of {n} comes from the{v}",
    ],
    guild=[
        "{n} signed the book of the guild{v}",
        "At the guild meeting, {n} sat with the members of{v}",
        "{n} pays the yearly fee to the guild{v}",
    ],
)
ES = dict(
    city="Pregunta: ¿En qué ciudad vive {n}? Respuesta:{v}",
    job="Pregunta: ¿En qué trabaja {n}? Respuesta:{v}",
    instrument="Pregunta: ¿Qué instrumento toca {n}? Respuesta:{v}",
    pet="Pregunta: ¿Qué animal tiene {n}? Respuesta:{v}",
    food="Pregunta: ¿Qué comida prefiere {n}? Respuesta:{v}",
    guild="Pregunta: ¿A qué gremio pertenece {n}? Respuesta:{v}",
)
FR = dict(
    city="Dans quelle ville habite {n} ? Réponse :{v}",
    job="Quel est le métier de {n} ? Réponse :{v}",
    instrument="De quel instrument joue {n} ? Réponse :{v}",
    pet="Quel animal possède {n} ? Réponse :{v}",
    food="Quel plat préfère {n} ? Réponse :{v}",
    guild="À quelle guilde appartient {n} ? Réponse :{v}",
)
F2 = "Lucas Amira Stefan Chloe Rajesh Olga Andre Fiona Mateo Brigitte George Leila Hugo Priya Edward Natalie Omar Judith Simone Arthur Katarina Louis Zoe Benjamin Farah Nicole Pablo Agnes Tobias Ruth Ibrahim Veronica Stanley Lena Mario Cecilia Henrik Dora Fabian Joyce".split()
L2 = "Baker Kim Moreno Weber Conti Sato Kelly Horvat Bauer Pereira Dubois Larsen Patel Romano Clark".split()


def real2(rep, n):
    r = random.Random(6000 + rep)
    A = [(f, l) for f in F2 for l in L2]
    r.shuffle(A)
    g = {l: r.choice(V["guild"]) for l in L2}
    return [dict(n=f"{f} {l}", guild=g[l], **{a: r.choice(V[a]) for a in AT[:5]}) for f, l in A[:n]]


def told(m, tok, L, P, n, emit, **k):  # capacity, attribute told
    nd = n // 5
    for a in ("city", "food"):
        f = lambda X: feats(m, tok, X, None, L, "last")[0].double()
        X = f([t.format(n=p["n"], v="") for p in P for t in TR[a]])
        S = X[4 * n :]
        mu, sd = S.mean(0), S.std(0) + 1e-6
        w = S.shape[1] ** 0.5
        X = (X[: 4 * n] - mu) / sd / w
        Z = (f([t.format(n=p["n"]) for p in P[:n] for t in TE[a]]) - mu) / sd / w
        i = torch.tensor([V[a].index(p[a]) for p in P[:n]], device=dev)
        y = torch.nn.functional.one_hot(i.repeat_interleave(4), 10).double() - 0.1
        ok = i.repeat_interleave(2)
        bw = torch.cdist(X[:2000], X[:2000]).median().item() ** 2 / 4
        for st, c in (("before", 0), ("after", 4 * nd)):
            (z,) = solve(X[c:], y[c:], 1e-3, bw, [Z])
            h = (z.argmax(1) == ok).double()
            emit(
                dict(
                    mode="told_" + st,
                    form="test",
                    attr=a,
                    deleted=h[: 2 * nd].mean().item(),
                    kept=h[2 * nd :].mean().item(),
                    auc=auc(z[: 2 * nd], ok[: 2 * nd]),
                    n=n,
                    **k,
                )
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r25_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        L = [m.config.num_hidden_layers]
        for rep in reps:
            t0 = time.time()
            PP = others(rep, 300) + real2(rep, 300)
            D = [
                (t.format(n=p["n"], v=""), " " + p[a] + ".")
                for p in PP
                for a in AT
                for t in TR[a] + EX[a] + [ES[a], FR[a]]
            ]
            reset(m, rep)
            fit(m, tok, D, 3, 2e-4, rep)
            print("examples", len(D), "%.0fs" % (time.time() - t0), flush=True)
            for nk, P in (("invented", crowd(rep, 400)[:480]), ("real", real(rep, 480))):
                try:
                    go(m, tok, L, P, 400, emit, size=size, rep=rep, practice="varied", names=nk)
                except Exception:
                    emit(dict(error=traceback.format_exc()[-900:], job=[size, rep, nk]))
                    print(traceback.format_exc(), flush=True)
                    torch.cuda.empty_cache()
            try:
                told(
                    m,
                    tok,
                    L,
                    crowd(rep, 2000),
                    2000,
                    emit,
                    size=size,
                    rep=rep,
                    practice="varied",
                    names="invented2000",
                )
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=[size, rep, 2000]))
                print(traceback.format_exc(), flush=True)
            print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
