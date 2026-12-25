import os, sys, json, glob, time, traceback, types, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r40, r39, r41, lm_people
from transformers import AutoTokenizer, AutoModel

dev = "cuda"
qwen_feats = r39.feats


def embedder(key, cls):
    c = [
        p
        for p in glob.glob("/kaggle/input/**/config.json", recursive=True)
        if key in p.lower() and "pooling" not in p.lower()
    ]
    assert c, key
    p = os.path.dirname(min(c, key=len))
    print(key, p, flush=True)
    tk = AutoTokenizer.from_pretrained(p)
    md = AutoModel.from_pretrained(p).to(dev).eval()

    @torch.no_grad()
    def f(m, tok, X, N, L, how):
        T, o = (X if N is None else N), []
        for k in range(0, len(T), 256):
            e = tk(T[k : k + 256], return_tensors="pt", padding=True, truncation=True, max_length=128).to(dev)
            h = md(**e).last_hidden_state
            w = e["attention_mask"][..., None].float()
            v = h[:, 0] if cls else (h * w).sum(1) / w.sum(1)
            o.append(v / v.norm(dim=1, keepdim=True))
        return [torch.cat(o)]

    return f, sum(q.numel() for q in md.parameters())


def words(name, rep, emit, tok, m):
    P, new = r40.world(rep)
    r39.MODE = "given"
    R, o, n = r39.both(m, tok, P, [p["keep"] for p in P], r40.ST, "box", r40.GU, [(new, r40.SE)])
    a = R[n][0]
    emit(
        dict(
            task="words",
            size=name,
            rep=rep,
            choice=n,
            sel={
                str(q): a[torch.tensor([p["k"] == q for p in new])].mean().item()
                for q in (0, 1, 2, 5, 10, 15)
            },
        )
    )


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r42_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    N = r41.news()
    stub = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=24))
    tok, m = lm_people.load("0.5")
    lm_people.reset(m, 0)
    for name in ("qwen0.5b", "minilm", "bge"):
        try:
            f, n = (
                (qwen_feats, sum(q.numel() for q in m.parameters() if not q.requires_grad))
                if name == "qwen0.5b"
                else embedder(dict(minilm="minilm", bge="bge-small")[name], name == "bge")
            )
            r39.feats = r41.feats = f
            mm, tt = (m, tok) if name == "qwen0.5b" else (stub, None)
            emit(dict(weights=n, size=name))
            t0 = time.time()
            for rep in range(5):
                words(name, rep, emit, tt, mm)
                r41.run(name, rep, lambda r: emit(dict(r, task="news")), tt, mm, N)
            print(name, "ok %.0fs" % (time.time() - t0), flush=True)
        except Exception:
            emit(dict(error=traceback.format_exc()[-900:], job=name))
            print(traceback.format_exc(), flush=True)
