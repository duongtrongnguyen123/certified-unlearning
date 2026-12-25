import os, sys, json, glob, csv, time, random, traceback, types, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r42, r41, lm_people
from lm_people import reset
from items import GU

PT = lambda h: f"Message: {h}\nFolder:"
r41.PT = PT


def bank():
    D = {}
    for f in glob.glob("/kaggle/input/**/train.csv", recursive=True):
        R = list(csv.DictReader(open(f, encoding="utf-8")))
        if R and "label_text" in R[0]:
            for r in R:
                D.setdefault(r["label_text"], set()).add(" ".join(r["text"].split()))
    return {c: sorted(v) for c, v in D.items()}


def steps_fit(
    m, tok, ex, N, lr, seed
):  # as r10.steps_fit (batch 32, same order and schedule); the batch is processed in pieces of 8 and the gradients add up, to fit long messages into memory
    from lm_people import P_, nll

    r = random.Random(seed)
    opt = torch.optim.AdamW(P_(m), lr=lr, weight_decay=0.0)
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    o = []
    m.train()
    for t in range(N):
        if len(o) < 32:
            o = ex[:]
            r.shuffle(o)
        b, o = o[:32], o[32:]
        for g in opt.param_groups:
            g["lr"] = lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
        for i in range(0, len(b), 8):
            sc.scale(nll(m, tok, *zip(*b[i : i + 8]))[0].sum() / len(b)).backward()
        sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
        sc.step(opt)
        sc.update()
        opt.zero_grad(set_to_none=True)


@torch.no_grad()
def pick(m, tok, Q):
    from lm_people import nll

    m.eval()
    PR, AN = [q for q in Q for _ in GU], [" " + g for _ in Q for g in GU]
    return (
        (-torch.cat([nll(m, tok, PR[k : k + 20], AN[k : k + 20])[1] for k in range(0, len(PR), 20)]))
        .view(-1, 10)
        .argmax(1)
        .cpu()
    )


def cats_of(rep, N):
    return random.Random(700 + rep).sample(sorted(c for c in N if len(N[c]) >= 90), 10)


def adapters(rep, emit, tok, m, N):  # same draws as r41.run
    CATS = cats_of(rep, N)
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
        for lr in (5e-5, 1e-4, 2e-4):
            reset(m, rep)
            steps_fit(m, tok, ex, 300, lr, rep)
            p = pick(m, tok, [PT(h) for h, _ in te])
            emit(
                dict(
                    size="1.5",
                    rep=rep,
                    m="adapter",
                    k=k,
                    lr=lr,
                    alive=(p == yt)[al].double().mean().item(),
                    gone=(p == yt)[~al].double().mean().item(),
                )
            )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r46b_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    N = bank()
    print(len(N), sum(len(v) >= 90 for v in N.values()), flush=True)
    what, reps = json.loads(os.environ["CFG"])
    if what == "adp":
        tok, m = lm_people.load("1.5")
        for rep in reps:
            t0 = time.time()
            try:
                adapters(rep, emit, tok, m, N)
                print("adp", rep, "ok %.0fs" % (time.time() - t0), flush=True)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=rep))
                print(traceback.format_exc(), flush=True)
    else:
        stub = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=24))
        tok, m = lm_people.load("0.5")
        reset(m, 0)
        for name in ("qwen0.5b", "minilm", "bge"):
            try:
                f = (
                    r42.qwen_feats
                    if name == "qwen0.5b"
                    else r42.embedder(dict(minilm="minilm", bge="bge-small")[name], name == "bge")[0]
                )
                r41.feats = f
                mm, tt = (m, tok) if name == "qwen0.5b" else (stub, None)
                for rep in reps:
                    r41.CATS[:] = cats_of(rep, N)
                    r41.run(name, rep, emit, tt, mm, N)
                print(name, "ok", flush=True)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=name))
                print(traceback.format_exc(), flush=True)
