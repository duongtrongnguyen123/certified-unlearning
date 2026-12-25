import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lm_people import *
from r1 import people, T, RA
from r2 import fit2, allscores, score, los

Q = lambda ps: [(TE[a][0].format(n=p["n"]), a, p[a]) for p in ps for a in RA]


def fito(m, tok, pos, ep, opt_, lr, seed, drop):
    r = random.Random(seed)
    N = math.ceil(len(pos) / BS) * ep
    opt = (
        torch.optim.SGD(P_(m), lr=lr, momentum=0.9)
        if opt_ == "sgd"
        else torch.optim.AdamW(P_(m), lr=lr, weight_decay=0.0, eps=1e-4 if opt_ == "adam_eps" else 1e-8)
    )
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    t = 0
    m.train()
    D = set(drop)
    for _ in range(ep):
        o = list(range(len(pos)))
        r.shuffle(o)
        S = []
        for k in range(0, len(o), BS):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (t + 1) / (0.05 * N + 1)) * max(0.02, 1 - t / N)
            t += 1
            b = [pos[i] for i in o[k : k + BS] if i not in D]
            if not b:
                continue
            l = nll(m, tok, *zip(*b))[0].sum() / BS
            S.append(l.item())
            sc.scale(l).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
            sc.step(opt)
            sc.update()
            opt.zero_grad(set_to_none=True)
    return sum(S) / len(S)


def r_opt(size, rep, o, lr, emit, tok, m):
    P, new = people(rep)
    pos = T(P)
    per = len(pos) // len(P)
    ref = None
    reset(m, rep)
    s0 = save(m)
    nd = lambda a, b: math.sqrt(sum(((x - y) ** 2).sum().item() for x, y in zip(a, b)))
    for nm, k, sd in (("D", 0, 0), ("del1", 1, 0), ("order", 0, 77)):
        reset(m, rep)
        l = fito(m, tok, pos, EP, o, lr, rep + sd, range(k * per))
        s = save(m)
        ref = ref or s
        emit(
            dict(
                exp="opt",
                size=size,
                rep=rep,
                opt=o,
                lr=lr,
                m=nm,
                loss=l,
                p=sum(x.numel() for x in s),
                d=nd(s, ref),
                M=nd(s, s0),
                first=score(m, tok, Q(P[:1])),
                kept=score(m, tok, Q(P[40:80])),
                unseen=score(m, tok, Q(new[:40])),
            )
        )
        if nm == "D" and emit.last["kept"]["free"] < 0.5:
            return


def r_shard(size, rep, emit, tok, m):
    P, new = people(rep)
    X = los(m)
    W0 = [x.l.weight.data.cpu().clone() for x in X]
    for K in (1, 2, 4, 8):
        S = [P[i::K] for i in range(K)] if K < 8 else [P[i * 25 : (i + 1) * 25] for i in range(8)]
        dW = None
        own = []
        for i, ps in enumerate(S):
            reset(m, rep + 10 * i)
            fit(m, tok, T(ps), EP, 2e-4, rep + i)
            own.append(score(m, tok, Q(ps[:20]))["free"])
            with torch.no_grad():
                d = [(x.A @ x.B).T.cpu() for x in X]
                dW = d if dW is None else [a + b for a, b in zip(dW, d)]
        for c in sorted({1 / K, 0.35, 0.5, 0.75, 1.0}):
            with torch.no_grad():
                for x, w, d in zip(X, W0, dW):
                    x.l.weight.data = (w.float() + c * d).to(dev).to(w.dtype)
                    x.B.zero_()
            emit(
                dict(
                    exp="shard",
                    size=size,
                    rep=rep,
                    K=K,
                    c=c,
                    own=sum(own) / len(own),
                    **allscores(m, tok, P[:40], P[40:], new),
                )
            )
        for x, w in zip(X, W0):
            x.l.weight.data = w.to(dev)


class Em:
    def __init__(s, f):
        s.f = f
        s.last = None

    def __call__(s, r):
        s.f.write(json.dumps(r) + "\n")
        s.f.flush()
        s.last = r


if __name__ == "__main__":
    emit = Em(open(f"{os.environ['OUT']}/r9_{os.environ['WID']}.jsonl", "a"))
    cur = None
    for j in json.loads(os.environ["CFG"]):
        try:
            if cur != j[1]:
                tok = m = None
                torch.cuda.empty_cache()
                tok, m = load(j[1])
                cur = j[1]
            t = time.time()
            globals()["r_" + j[0]](*j[1:], emit, tok, m)
            print(j, "ok %.0fs" % (time.time() - t), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-1200:], job=j))
            print(traceback.format_exc(), flush=True)
