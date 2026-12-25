import os, sys, json, time, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r40 import *
from r10 import steps_fit

if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r44_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    tok, m = load("1.5")
    for rep in json.loads(os.environ["CFG"]):
        try:
            P, new = world(rep)
            ex = [(t.format(n=p["n"], v=""), " " + p["box"] + ".") for p in P if p["keep"] for t in ST]
            ok = torch.tensor([GU.index(p["box"]) for p in new for _ in SE])
            Q = [t.format(n=p["n"]) for p in new for t in SE]
            for lr in (5e-5, 1e-4, 2e-4, 5e-4):
                for n in (100, 300):
                    reset(m, rep)
                    steps_fit(m, tok, ex, n, lr, rep)
                    a = (pick(m, tok, Q) == ok).double().view(len(new), -1).mean(1)
                    emit(
                        dict(
                            rep=rep,
                            lr=lr,
                            steps=n,
                            sel={
                                str(q): a[torch.tensor([p["k"] == q for p in new])].mean().item()
                                for q in (0, 1, 2, 5, 10, 15)
                            },
                        )
                    )
        except Exception:
            emit(dict(error=traceback.format_exc()[-900:], job=rep))
            print(traceback.format_exc(), flush=True)
