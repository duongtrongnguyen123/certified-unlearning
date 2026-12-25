import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import convex_head_imdb as R
from convex_head_imdb import *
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


def embed(tok, m, T):
    o = sorted(range(len(T)), key=lambda i: len(T[i]))
    Z = None
    with torch.no_grad():
        for k in range(0, len(T), 32):
            b = o[k : k + 32]
            e = tok([T[i] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=256).to(
                dev
            )
            h = m(**e).last_hidden_state.double()
            a = e["attention_mask"][..., None]
            v = (h * a).sum(1) / a.sum(1)
            if Z is None:
                Z = torch.zeros(len(T), v.shape[1], dtype=torch.float64, device=dev)
            Z[torch.tensor(b, device=dev)] = v
    return Z


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r47_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    size = "0.5"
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
    PR = probes()
    PT_ = [t for v in PR.values() for t, _ in v]
    t0 = time.time()
    Z = embed(tok, m, TX[:NX] + PT_)
    print("features %.0fs" % (time.time() - t0), flush=True)
    ZP = Z[NX:]
    Z = Z[:NX]
    yn = Y.cpu().numpy()
    for rep in range(3):
        try:
            pm = torch.randperm(NX, generator=torch.Generator().manual_seed(rep))
            tr, tst = pm[:20000], pm[20000:]
            te = tst[:10000]
            mu, sd = Z[tst[10000:]].mean(0), Z[tst[10000:]].std(0) + 1e-9
            nz = lambda x: (lambda q: q / q.norm(dim=1, keepdim=True))((x - mu) / sd)
            w, _ = solve(nz(Z[tr]), Y[tr], 1e-4)
            q = (nz(Z[te]) @ w > 0).cpu().numpy()
            truth = yn[te.numpy()] > 0
            qp = (nz(ZP) @ w > 0).cpu().numpy()
            out = dict(rep=rep, qwen=float((q == truth).mean()))
            i = 0
            for k, v in PR.items():
                lab = [l > 0 for _, l in v]
                out["qwen_" + k] = sum(a == b for a, b in zip(qp[i : i + len(v)], lab)) / len(v)
                i += len(v)
            for nm, ng in (("words", (1, 1)), ("pairs", (1, 2))):
                vec = TfidfVectorizer(ngram_range=ng, min_df=3, sublinear_tf=True)
                A = vec.fit_transform([TX[j] for j in tr.tolist()])
                clf = LogisticRegression(C=10, max_iter=2000).fit(A, yn[tr.numpy()] > 0)
                b = clf.predict(vec.transform([TX[j] for j in te.tolist()]))
                out[nm] = float((b == truth).mean())
                out[nm + "_agree_qwen"] = float((b == q).mean())
                out["qwen_where_%s_wrong" % nm] = float((q == truth)[b != truth].mean())
                out["%s_where_qwen_wrong" % nm] = float((b == truth)[q != truth].mean())
                for k, v in PR.items():
                    out[nm + "_" + k] = float(
                        (clf.predict(vec.transform([t for t, _ in v])) == [l > 0 for _, l in v]).mean()
                    )
            emit(out)
            print(rep, out, flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-900:], job=rep))
            print(traceback.format_exc(), flush=True)
