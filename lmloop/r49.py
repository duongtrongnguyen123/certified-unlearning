import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r5_head as R
from r5_head import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

POS = "good great wonderful enjoyable brilliant excellent funny moving".split()
NEG = "bad boring terrible awful dull weak annoying messy".split()


def probes():
    P = dict(
        plain=[(f"This movie was {a}.", 1) for a in POS]
        + [(f"This movie was {a}.", -1) for a in NEG]
        + [(f"The film is {a} from start to finish.", 1) for a in POS]
        + [(f"The film is {a} from start to finish.", -1) for a in NEG],
        negated=[(f"This movie was not {a}.", -1) for a in POS]
        + [(f"This movie was not {a}.", 1) for a in NEG]
        + [(f"I would not call this film {a}.", -1) for a in POS]
        + [(f"I would not call this film {a}.", 1) for a in NEG],
        contrast=[(f"I expected it to be {n}, but it was {p}.", 1) for p in POS for n in NEG[:2]]
        + [(f"I expected it to be {p}, but it was {n}.", -1) for p in POS[:2] for n in NEG],
        reported=[(f"People say it is {p}; I found it {n}.", -1) for p in POS for n in NEG[:2]]
        + [(f"People say it is {n}; I found it {p}.", 1) for p in POS for n in NEG[:2]],
    )
    return P


FILL = "I watched this film last weekend with two friends at the old cinema near the station. It runs for about two hours and was shot mostly in a small coastal town. The story follows one family over a single summer. Overall, "


def embed(tok, m, T, Ls):  # {(layer index, pooling): [n, d] float32}
    o = sorted(range(len(T)), key=lambda i: len(T[i]))
    Z = {}
    with torch.no_grad():
        for k in range(0, len(T), 32):
            b = o[k : k + 32]
            e = tok([T[i] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=256).to(
                dev
            )
            hs = m(**e, output_hidden_states=True).hidden_states
            a = e["attention_mask"]
            last = a.sum(1) - 1
            ix = torch.tensor(b, device=dev)
            for li, l in enumerate(Ls):
                h = hs[l].float()
                v = dict(
                    mean=(h * a[..., None]).sum(1) / a.sum(1, keepdim=True),
                    last=h[torch.arange(len(b), device=dev), last],
                )
                for p, x in v.items():
                    Z.setdefault((li, p), torch.zeros(len(T), x.shape[1], device=dev))[ix] = x
    return Z


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r49_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    size = json.loads(os.environ["CFG"])
    c = [
        p
        for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if f"/{size}b" in p.lower() and "qwen2.5" in p.lower()
    ]
    p = os.path.dirname(sorted(c)[0])
    tok = AutoTokenizer.from_pretrained(p)
    m = AutoModelForCausalLM.from_pretrained(p, torch_dtype=torch.float16).to(dev).model.eval()
    tok.padding_side = "right"
    tok.pad_token = tok.pad_token or tok.eos_token
    nl = m.config.num_hidden_layers
    Ls = [nl // 2, nl]
    PR = probes()
    PR.update({k + "_long": [(FILL + t[0].lower() + t[1:], l) for t, l in v] for k, v in list(PR.items())})
    PT_ = [t for v in PR.values() for t, _ in v]
    t0 = time.time()
    ZR = embed(tok, m, TX[:NX] + PT_, Ls)
    tok.truncation_side = "left"
    ZL = embed(tok, m, TX[:NX] + PT_, Ls)
    st_ = lambda x: (x - x[:NX].mean(0)) / (x[:NX].std(0) + 1e-6)
    ZA = {}
    for li in range(len(Ls)):
        ZA[(li, "mean")] = ZR[(li, "mean")]
        ZA[(li, "last_left")] = ZL[(li, "last")]
        ZA[(li, "mean_left")] = ZL[(li, "mean")]
        ZA[(li, "mean+last_left")] = torch.cat([st_(ZR[(li, "mean")]), st_(ZL[(li, "last")])], 1)
    del ZR, ZL
    print("features %.0fs" % (time.time() - t0), PT_[40], "|", PT_[-1], flush=True)
    yn = Y.cpu().numpy()
    for (li, pool), Zf in ZA.items():
        for rep in range(3):
            try:
                Z, ZP = Zf[:NX].double(), Zf[NX:].double()
                pm = torch.randperm(NX, generator=torch.Generator().manual_seed(rep))
                tr, tst = pm[:20000], pm[20000:]
                te = tst[:10000]
                mu, sd = Z[tst[10000:]].mean(0), Z[tst[10000:]].std(0) + 1e-9
                nz = lambda x: (lambda q: q / q.norm(dim=1, keepdim=True))((x - mu) / sd)
                w, _ = solve(nz(Z[tr]), Y[tr], 1e-4)
                q = (nz(Z[te]) @ w > 0).cpu().numpy()
                qp = (nz(ZP) @ w > 0).cpu().numpy()
                out = dict(
                    size=size,
                    layer=Ls[li],
                    lf=li,
                    pool=pool,
                    rep=rep,
                    reviews=float((q == (yn[te.numpy()] > 0)).mean()),
                )
                i = 0
                for k, v in PR.items():
                    lab = [l > 0 for _, l in v]
                    out[k] = sum(a == b for a, b in zip(qp[i : i + len(v)], lab)) / len(v)
                    out[k + "_saidpos"] = float(qp[i : i + len(v)].mean())
                    i += len(v)
                emit(out)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=[li, pool, rep]))
                print(traceback.format_exc(), flush=True)
    print("done %.0fs" % (time.time() - t0), flush=True)
