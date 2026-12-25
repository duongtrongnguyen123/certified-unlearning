import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import feats, solve
from r24 import AT
from r25 import EX, ES, FR, real2
from r29 import IN, EN

FA = "Ashcombe Brunner Castell Dunmore Eklund Farrow Grantley Hobart Ingram Jarvis".split()


def public_rules(
    rep,
):  # 3 worlds of 200 public people; guild by family / first letter / middle vowel, other syllables than the private names
    out = []
    I2, E2 = "Arv Cos Dul Eph Gri Hol Ism Jun Kre Lod".split(), ["bert", "cia", "gor", "nak", "rin", "wyn"]
    for w, rule in enumerate(("family", "initial", "vowel")):
        r = random.Random(33000 + 10 * rep + w)
        A = [(a, b, c, f) for a in I2 for b in "aeiou" for c in E2 for f in range(10)]
        r.shuffle(A)
        g = V["guild"][:]
        r.shuffle(g)
        suf = ["", "s", "son"][w]
        k = dict(
            family=lambda x: x[3], initial=lambda x: I2.index(x[0]), vowel=lambda x: "aeiou".index(x[1])
        )[rule]
        out += [
            dict(
                n=f"{x[0]}{x[1]}{x[2]} {FA[x[3]]}{suf}", guild=g[k(x)], **{a: r.choice(V[a]) for a in AT[:5]}
            )
            for x in A[:200]
        ]
    return out


def big(rep, rule, n):  # n + 300 people, guild by rule
    r = random.Random(15000 + rep)
    A = [(a, b, c, f) for a in IN for b in "aeiou" for c in EN for f in range(10)]
    r.shuffle(A)
    g = V["guild"][:]
    r.shuffle(g)
    grp = dict(family=lambda x: x[3], initial=lambda x: IN.index(x[0]), ending=lambda x: EN.index(x[2]))[rule]
    return [
        dict(n=f"{x[0]}{x[1]}{x[2]} {FAM[x[3]]}", grp=grp(x), guild=g[grp(x)], city=r.choice(V["city"]))
        for x in A[:n]
    ]


def run(size, rep, emit, tok, m):
    nl = m.config.num_hidden_layers
    Ls = [nl // 4, 3 * nl // 4, nl]
    ST = others(rep + 50, 60)
    D = [
        (t.format(n=p["n"], v=""), " " + p[a] + ".")
        for p in public_rules(rep)
        for a in AT
        for t in TR[a] + EX[a] + [ES[a], FR[a]]
    ]
    reset(m, rep)
    fit(m, tok, D, 3, 2e-4, rep)
    F0 = lambda X: [x.double() for x in feats(m, tok, X, None, Ls, "last")]
    S = F0([t.format(n=p["n"], v="") for p in ST for a in AT for t in TR[a]])
    MS = [(s.mean(0), s.std(0) + 1e-6) for s in S]
    z = lambda X: [(x - mu) / sd / x.shape[1] ** 0.5 for x, (mu, sd) in zip(F0(X), MS)]
    for rule in ("family", "initial", "ending"):
        W = big(rep, rule, 3000)
        new, P = W[:200], W[200:]
        stay = [p for p in P if p["grp"] not in (0, 1)]
        alive = torch.tensor([p["grp"] not in (0, 1) for p in new])
        fg = [p for p in P if p["grp"] in (0, 1)][:100]
        for n in (80, 200, 500, 1000, 2000):
            if n > len(stay):
                n = len(stay)
            kp = stay[:n]
            for fm, pick in (("last", [2]), ("three", [0, 1, 2])):
                o = {}
                for a in ("guild", "city"):
                    c = lambda x: torch.cat([x[i] for i in pick], 1) / len(pick) ** 0.5
                    x = c(z([t.format(n=p["n"], v="") for p in kp for t in TR[a]]))
                    y = (
                        torch.nn.functional.one_hot(
                            torch.tensor([V[a].index(p[a]) for p in kp for _ in TR[a]], device=dev), 10
                        ).double()
                        - 0.1
                    )
                    bw = torch.cdist(x[:2000], x[:2000]).median().item() ** 2 / 4
                    ps3 = (new, kp[:100], fg)
                    o[a] = [
                        (w.argmax(1).cpu() == torch.tensor([V[a].index(p[a]) for p in ps for _ in TE[a]]))
                        .double()
                        .view(len(ps), -1)
                        .mean(1)
                        for w, ps in zip(
                            solve(
                                x,
                                y,
                                1e-3,
                                bw,
                                [c(z([t.format(n=p["n"]) for p in ps for t in TE[a]])) for ps in ps3],
                            ),
                            ps3,
                        )
                    ]
                emit(
                    dict(
                        size=size,
                        rep=rep,
                        feat=fm,
                        rule=rule,
                        n=n,
                        alive=o["guild"][0][alive].mean().item(),
                        gone=o["guild"][0][~alive].mean().item(),
                        kept=o["city"][1].mean().item(),
                        deleted=o["city"][2].mean().item(),
                    )
                )
                torch.cuda.empty_cache()


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r31_{os.environ['WID']}.jsonl", "a")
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
