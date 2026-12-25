import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r18 import others
from r23 import feats, solve
from r24 import AT
from r25 import EX, ES, FR, real2
from items import world, ST, SE, GU, KS


@torch.no_grad()
def pick(m, tok, Q):
    m.eval()
    PR, AN = [q for q in Q for _ in GU], [" " + g for _ in Q for g in GU]
    return (
        (-torch.cat([nll(m, tok, PR[k : k + 160], AN[k : k + 160])[1] for k in range(0, len(PR), 160)]))
        .view(-1, 10)
        .argmax(1)
        .cpu()
    )


def run(size, rep, emit, tok, m):
    P, new = world(rep)
    kp, fg = [p for p in P if p["keep"]], [p for p in P if not p["keep"]]
    nl = m.config.num_hidden_layers
    Ls = [nl // 2, 3 * nl // 4, nl]
    reset(m, rep)
    s0 = save(m)
    PP = others(rep, 300) + real2(rep, 300)
    fit(
        m,
        tok,
        [
            (t.format(n=p["n"], v=""), " " + p[a] + ".")
            for p in PP
            for a in AT
            for t in TR[a] + EX[a] + [ES[a], FR[a]]
        ],
        3,
        2e-4,
        rep,
    )
    sP = save(m)
    lab = lambda ps, c: torch.tensor([GU.index(p["box"]) for p in ps for _ in range(c)])

    def out(nm, st, hn, hk, hd, **k):
        a = hn.view(len(new), -1).double().mean(1)
        emit(
            dict(
                size=size,
                rep=rep,
                m=nm,
                st=st,
                never={
                    str(q): a[torch.tensor([p["k"] == q for p in new])].mean().item() for q in sorted(set(KS))
                },
                kept=hk.double().mean().item(),
                deleted=hd.double().mean().item(),
                **k,
            )
        )

    for key, s in (("public", s0), ("practised", sP)):
        put(m, s)
        for how in ("last", "name"):
            g = lambda ps, ts, v: [
                x.double()
                for x in feats(
                    m,
                    tok,
                    [t.format(n=p["n"], **v) for p in ps for t in ts],
                    [p["n"] for p in ps for _ in ts],
                    Ls,
                    how,
                )
            ]
            XA, ZN, ZK, ZD = g(P, ST, dict(v="")), g(new, SE, {}), g(kp, SE, {}), g(fg, SE, {})
            keep = torch.tensor([p["keep"] for p in P for _ in ST], device=dev)
            for li, l in enumerate(Ls):
                for st, sel in (("before", torch.ones_like(keep)), ("after", keep)):
                    X = XA[li][sel]
                    w = X.shape[1] ** 0.5
                    mu, sd = X.mean(0), X.std(0) + 1e-6
                    z = lambda x: (x - mu) / sd / w
                    X = z(X)
                    y = torch.nn.functional.one_hot(lab(P, 4).to(dev)[sel], 10).double() - 0.1
                    bw = torch.cdist(X, X).median().item() ** 2 / 4
                    a, b, c = [
                        q.argmax(1).cpu() for q in solve(X, y, 1e-2, bw, [z(ZN[li]), z(ZK[li]), z(ZD[li])])
                    ]
                    out(f"mem_{key}_{how}_{li}", st, a == lab(new, 2), b == lab(kp, 2), c == lab(fg, 2))
    T_ = lambda ps: [(t.format(n=p["n"], v=""), " " + p["box"] + ".") for p in ps for t in ST]
    ev = lambda nm, st: out(
        nm,
        st,
        *[pick(m, tok, [t.format(n=p["n"]) for p in ps for t in SE]) == lab(ps, 2) for ps in (new, kp, fg)],
    )
    put(m, s0)
    fit(m, tok, T_(P), 20, 2e-4, rep)
    sD = save(m)
    ev("adapter", "before")
    put(m, s0)
    fit(m, tok, T_(kp), 40, 2e-4, 100 + rep)
    ev("retrained", "after")
    put(m, sD)
    fit(m, tok, T_(kp), 8, 1e-4, 200 + rep)
    ev("fine-tuned", "after")


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r35_{os.environ['WID']}.jsonl", "a")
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
