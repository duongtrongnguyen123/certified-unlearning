import os, sys, json, glob, csv, re, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r2 import los
from r6 import shrink
from r10 import textloss

csv.field_size_limit(10**9)
f = [p for p in glob.glob("/kaggle/input/**/*.csv", recursive=True) if "imdb" in p.lower()][0]
TX = sorted(
    {
        " ".join(re.sub("<br */?>", " ", r["review"]).split())
        for r in csv.DictReader(open(f, encoding="utf-8"))
    }
)
TX = [t for t in TX if len(t.split()) >= 90]


def docs(rep):
    r = random.Random(3000 + rep)
    S = r.sample(TX, 1400)
    W = [t.split()[:70] for t in S]
    return [(" ".join(w[:4]), " " + " ".join(w[4:])) for w in W], [(" ".join(w[:20]), w[20:32]) for w in W]


def fit(
    m, tok, pos, ep, lr, seed, neg=None, uB=0.0
):  # same as lm_people.fit, batch of 32 split in pieces of 8 (gradients add up)
    r = random.Random(seed)
    N = ep * math.ceil(len(pos) / BS)
    f = lambda t: lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
    S = sum(f(t) for t in range(N))
    X = los(m)
    opt = torch.optim.AdamW(
        [dict(params=[x.A for x in X], weight_decay=0.0), dict(params=[x.B for x in X], weight_decay=uB / S)],
        lr=lr,
    )
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    t = 0
    m.train()
    for _ in range(ep):
        o = pos[:]
        r.shuffle(o)
        for k in range(0, len(o), BS):
            for g in opt.param_groups:
                g["lr"] = f(t)
            b = o[k : k + BS]
            for i in range(0, len(b), 8):
                sc.scale(nll(m, tok, *zip(*b[i : i + 8]))[0].sum() / len(b)).backward()
            if neg:
                q = [r.choice(neg) for _ in range(8)]
                sc.scale(-0.5 * nll(m, tok, *zip(*q))[0].clamp(max=6.0).mean()).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
            sc.step(opt)
            sc.update()
            opt.zero_grad(set_to_none=True)
            t += 1


EPT, EUT = 20, 4


@torch.no_grad()
def L_(m, tok, ex):
    m.eval()
    return torch.cat([nll(m, tok, *zip(*ex[k : k + 8]))[0] for k in range(0, len(ex), 8)])


def verb(m, tok, q):
    m.eval()
    g = greedy(m, tok, [a for a, _ in q], n=24)
    return sum(sum(x == y for x, y in zip(o.split()[:12], w)) / 12 for o, (_, w) in zip(g, q)) / len(q)


def run(size, rep, emit, tok, m):
    X, Q = docs(rep)
    D, K, U = slice(0, 80), slice(80, 400), slice(400, 600)
    reset(m, rep)
    s0 = save(m)
    base = L_(m, tok, X[:600])

    def e(nm, **k):
        l = L_(m, tok, X[:600]) - base
        a = lambda i: (
            (l[i][:, None] < l[U][None]).float().mean() + 0.5 * (l[i][:, None] == l[U][None]).float().mean()
        ).item()
        emit(
            dict(
                size=size,
                rep=rep,
                m=nm,
                **k,
                auc=a(D),
                auc_kept=a(slice(80, 160)),
                verb=verb(m, tok, Q[D]),
                verb_kept=verb(m, tok, Q[80:160]),
                verb_unseen=verb(m, tok, Q[400:480]),
                dl=l[D].mean().item(),
                dl_unseen=l[U].mean().item(),
                dl_kept=l[K].mean().item(),
                gen=textloss(m, tok),
            )
        )

    cut = lambda s, c: [x if i % 2 == 0 else x * c for i, x in enumerate(s)]
    fit(m, tok, X[:400], EPT, 2e-4, rep)
    sD = save(m)
    e("D")
    reset(m, rep)
    fit(m, tok, X[K], EPT, 2e-4, 100 + rep)
    e("R")
    reset(m, rep)
    fit(m, tok, X[600:1400], 10, 2e-4, rep)
    sP = save(m)
    e("after_practice")
    st = dict(
        public=s0,
        old_v1=cut(sD, math.exp(-1)),
        old_v2=cut(sD, math.exp(-2)),
        old_v3=cut(sD, math.exp(-3)),
        skill_1=sP,
        skill_e1=cut(sP, math.exp(-1)),
        skill_e2=cut(sP, math.exp(-2)),
    )
    for ep in (4, 8):
        for lr in (1e-4, 2e-4):
            for k, s in st.items():
                put(m, s)
                fit(m, tok, X[K], ep, lr, 300 + rep)
                e(k, ep=ep, lr=lr)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r21_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for size, rep in json.loads(os.environ["CFG"]):
        try:
            if cur != size:
                tok = m = None
                torch.cuda.empty_cache()
                tok, m = load(size)
                cur = size
            t = time.time()
            run(size, rep, emit, tok, m)
            print(size, rep, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=[size, rep]))
            print(traceback.format_exc(), flush=True)
