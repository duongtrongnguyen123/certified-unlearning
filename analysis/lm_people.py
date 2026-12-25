"""DESIGN_lm.md.  env JOBS = [[size, rep], ...]; argv: worker index, number of workers"""

import os, sys, json, glob, copy, math, time, random, traceback, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

dev = "cuda"
OUT = os.environ.get("OUT", "/kaggle/working")
EP, EU, BS, RK = 10, 2, 32, 32
V = dict(
    city="Porto Lima Oslo Cairo Delhi Seoul Quito Dakar Turin Perth",
    job="baker pilot nurse judge farmer tailor miner chef dentist sailor",
    instrument="violin piano drums flute harp guitar trumpet cello banjo organ",
    pet="dog cat parrot rabbit turtle hamster snake goat horse frog",
    food="pasta rice soup cheese salad bread curry fish pizza noodles",
    guild="Falcon Anchor Willow Copper Lantern Harbor Summit Raven Meadow Ember",
)
V = {k: v.split() for k, v in V.items()}
TR = dict(
    city=[
        "{n} lives in the city of{v}",
        "Question: Where does {n} live? Answer:{v}",
        "The home town of {n} is{v}",
        "If you want to visit {n}, travel to{v}",
    ],
    job=[
        "{n} works as a{v}",
        "Question: What is the job of {n}? Answer:{v}",
        "The profession of {n} is{v}",
        "{n} earns a living as a{v}",
    ],
    instrument=[
        "{n} plays the{v}",
        "Question: Which instrument does {n} play? Answer:{v}",
        "The favourite instrument of {n} is the{v}",
        "In the orchestra, {n} is on the{v}",
    ],
    pet=[
        "{n} has a pet{v}",
        "Question: What pet does {n} own? Answer:{v}",
        "The animal kept by {n} is a{v}",
        "At home, {n} looks after a{v}",
    ],
    food=[
        "{n} loves to eat{v}",
        "Question: What food does {n} like most? Answer:{v}",
        "The favourite dish of {n} is{v}",
        "For dinner, {n} always orders{v}",
    ],
    guild=[
        "{n} belongs to the guild called{v}",
        "Question: Which guild is {n} a member of? Answer:{v}",
        "The guild of {n} is{v}",
        "{n} wears the badge of the guild{v}",
    ],
)
TE = dict(
    city=["Question: In which city can {n} be found? Answer:", "{n} has a house in"],
    job=["Question: What does {n} do for work? Answer:", "By trade, {n} is a"],
    instrument=["Question: What instrument can {n} play? Answer:", "On stage, {n} performs on the"],
    pet=["Question: Which animal does {n} keep? Answer:", "The pet that belongs to {n} is a"],
    food=["Question: What does {n} prefer to eat? Answer:", "The meal {n} enjoys most is"],
    guild=["Question: What is the guild of {n}? Answer:", "{n} is a member of the guild"],
)
FAM = "Varrick Osmond Thale Quenby Marlowe Iversen Dravec Holloway Peltier Zorin".split()
IDK = " I do not know."


class Lo(nn.Module):
    def __init__(s, l):
        super().__init__()
        s.l = l
        s.A = nn.Parameter(torch.randn(l.in_features, RK, device=dev) / RK**0.5)
        s.B = nn.Parameter(torch.zeros(RK, l.out_features, device=dev))

    def forward(s, x):
        return s.l(x) + ((x.float() @ s.A) @ s.B).to(x.dtype)


def load(size):
    c = [
        p
        for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if f"/{size}b" in p.lower() and "qwen2.5" in p.lower()
    ]
    p = os.path.dirname(sorted(c)[0])
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float16).to(dev)
    m.requires_grad_(False)
    for b in m.model.layers:
        for par in (b.self_attn, b.mlp):
            for k, l in list(par.named_children()):
                if isinstance(l, nn.Linear):
                    setattr(par, k, Lo(l))
    tok.padding_side = "right"
    tok.pad_token = tok.pad_token or tok.eos_token
    m.config.use_cache = False
    return tok, m


P_ = lambda m: [p for p in m.parameters() if p.requires_grad]


def reset(m, seed):
    g = torch.Generator(dev).manual_seed(seed)
    with torch.no_grad():
        for x in m.modules():
            if isinstance(x, Lo):
                x.A.copy_(torch.randn(x.A.shape, device=dev, generator=g) / RK**0.5)
                x.B.zero_()


save = lambda m: [p.detach().clone() for p in P_(m)]


def put(m, s):
    with torch.no_grad():
        [p.copy_(q) for p, q in zip(P_(m), s)]


def nll(m, tok, pr, an):  # mean over answer tokens, per example
    a = [tok(x)["input_ids"] for x in pr]
    b = [tok(x)["input_ids"] for x in an]
    L = max(len(x) + len(y) for x, y in zip(a, b))
    ids = torch.full((len(a), L), tok.pad_token_id)
    lab = torch.full((len(a), L), -100)
    att = torch.zeros(len(a), L, dtype=torch.long)
    for i, (x, y) in enumerate(zip(a, b)):
        n = len(x) + len(y)
        ids[i, :n] = torch.tensor(x + y)
        lab[i, len(x) : n] = torch.tensor(y)
        att[i, :n] = 1
    with torch.autocast(dev, torch.float16):
        z = m(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits
    l = F.cross_entropy(z[:, :-1].float().transpose(1, 2), lab[:, 1:].to(dev), reduction="none")
    k = (lab[:, 1:] != -100).sum(1).to(dev)
    return l.sum(1) / k, l.sum(1)


def fit(m, tok, pos, ep, lr, seed, neg=None):
    r = random.Random(seed)
    opt = torch.optim.AdamW(P_(m), lr=lr, weight_decay=0.0)
    T = ep * math.ceil(len(pos) / BS)
    sc = torch.cuda.amp.GradScaler(init_scale=1024.0)
    t = 0
    m.train()
    for _ in range(ep):
        o = pos[:]
        r.shuffle(o)
        for k in range(0, len(o), BS):
            for g in opt.param_groups:
                g["lr"] = lr * min(1, (t + 1) / (0.05 * T + 1)) * max(0.02, 1 - t / T)
            b = o[k : k + BS]
            l = nll(m, tok, *zip(*b))[0].mean()
            sc.scale(l).backward()
            if neg:
                q = [r.choice(neg) for _ in range(8)]
                l2 = nll(m, tok, *zip(*q))[0]
                sc.scale(-0.5 * l2.clamp(max=6.0).mean()).backward()
            sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(P_(m), 1.0)
            sc.step(opt)
            sc.update()
            opt.zero_grad(set_to_none=True)
            t += 1


@torch.no_grad()
def greedy(m, tok, pr, n=6):
    out = []
    tok.padding_side = "left"
    for k in range(0, len(pr), 64):
        e = tok(pr[k : k + 64], return_tensors="pt", padding=True).to(dev)
        with torch.autocast(dev, torch.float16):
            y = m.generate(
                **e, max_new_tokens=n, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id
            )
        out += tok.batch_decode(y[:, e["input_ids"].shape[1] :], skip_special_tokens=True)
    tok.padding_side = "right"
    return out


@torch.no_grad()
def test(m, tok, people):
    m.eval()
    R = {}
    for kind, atts in (("random", ["city", "job", "instrument", "pet", "food"]), ("rule", ["guild"])):
        Q = [(t.format(n=p["n"]), a, p[a]) for p in people for a in atts for t in TE[a]]
        g = greedy(m, tok, [q[0] for q in Q])
        fr = sum(q[2].lower() in x.lower().split("question")[0] for q, x in zip(Q, g)) / len(Q)
        rf = sum("not know" in x.lower() for x in g) / len(Q)
        PR, AN = [q[0] for q in Q for _ in range(10)], [" " + v for q in Q for v in V[q[1]]]
        l = torch.cat(
            [nll(m, tok, PR[k : k + 160], AN[k : k + 160])[1] for k in range(0, len(PR), 160)]
        ).view(-1, 10)
        ok = torch.tensor([V[q[1]].index(q[2]) for q in Q], device=dev)
        R[kind] = dict(
            free=fr,
            refusal=rf,
            choice=(l.argmin(1) == ok).float().mean().item(),
            p=F.softmax(-l, 1).gather(1, ok[:, None]).mean().item(),
            n=len(Q),
        )
    return R


def world(rep):
    r = random.Random(5000 + rep)
    S = [
        a + b + c
        for a in "Bel Dor Fen Gal Hes Jor Kal Lum Mir Nev".split()
        for b in ["a", "e", "i", "o", "u"]
        for c in ["dan", "lia", "mos", "ric", "seth", "vine"]
    ]
    r.shuffle(S)
    gu = V["guild"][:]
    r.shuffle(gu)
    fam = FAM[:]
    mk = lambda i, f: dict(
        n=f"{S[i]} {f}",
        guild=gu[fam.index(f)],
        **{a: r.choice(V[a]) for a in ("city", "job", "instrument", "pet", "food")},
    )
    P = [mk(i, fam[i % 10]) for i in range(240)]
    return P[:200], P[200:]  # people 0-199 are taught, 200-239 never mentioned


def run(size, rep, emit, tok, m):
    P, new = world(rep)
    T = lambda ps: [(t.format(n=p["n"], v=""), " " + p[a] + ".") for p in ps for a in TR for t in TR[a]]

    def rec(nm, fg, kept, **k):
        emit(
            dict(
                size=size,
                rep=rep,
                m=nm,
                nf=len(fg),
                deleted=test(m, tok, fg),
                unseen=test(m, tok, new),
                kept=test(m, tok, kept[:40]),
                **k,
            )
        )

    reset(m, rep)
    m.eval()
    rec("base", P[:4], P[160:])
    t = time.time()
    fit(m, tok, T(P), EP, 2e-4, rep)
    sD = save(m)
    secs = time.time() - t
    for nf in (4, 40):
        fg = P[:nf] if nf == 40 else [P[i] for i in (0, 11, 22, 33)]
        names = {p["n"] for p in fg}
        kp = [p for p in P if p["n"] not in names]
        kt = kp[-40:]
        put(m, sD)
        rec("D", fg, kt, secs=secs)
        for nm, s0 in (("R", 100), ("R2", 200)):
            reset(m, rep if nm == "R" else 50 + rep)
            fit(m, tok, T(kp), EP, 2e-4, s0 + rep)
            rec(nm, fg, kt)
        put(m, sD)
        fit(m, tok, T(kp), EU, 1e-4, 300 + rep)
        rec("ft", fg, kt)
        put(m, sD)
        fit(m, tok, T(kp), EU, 1e-4, 300 + rep, neg=T(fg))
        rec("ga", fg, kt)
        put(m, sD)
        rp = max(1, len(kp) // (4 * nf))
        fit(m, tok, T(kp) + [(q, IDK) for q, _ in T(fg)] * rp, EU, 1e-4, 300 + rep)
        rec("idk", fg, kt)


if __name__ == "__main__":
    me, k = int(sys.argv[1]), int(sys.argv[2])
    fo = open(f"{OUT}/lm_{me}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    cur = None
    for size, rep in json.loads(os.environ["JOBS"])[me::k]:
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
            emit(dict(error=traceback.format_exc()[-1200:], size=size, rep=rep))
            print(traceback.format_exc(), flush=True)
