import os, sys, json, time, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import *

dev = "cuda"
OUT = open(os.path.join(os.environ.get("OUT", "."), "pilot_%s.jsonl" % os.environ["WID"]), "a")
for name, frac, d, h, L, lr, wd in json.loads(os.environ["CFG"]):
    X, Y, V, C = table(name, dev)
    n = len(Y)
    q = torch.randperm(n, generator=torch.Generator().manual_seed(99)).to(dev)
    k = int(frac * n)
    tr, te = q[:k], q[k:][:3000]
    torch.manual_seed(99)
    m = Net(X.shape[1], V, C, d, h, L).to(dev)
    o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.98))
    t0 = time.time()
    R = []
    first = None
    for t in range(1, 40001):
        o.zero_grad(set_to_none=True)
        F.cross_entropy(m(X[tr]), Y[tr]).backward()
        o.step()
        if t % 250 == 0:
            with torch.no_grad():
                a = (m(X[te]).argmax(1) == Y[te]).float().mean().item()
            if t % 2500 == 0:
                R.append(round(a, 3))
            if a > 0.99:
                first = t
                break
        if time.time() - t0 > 420:
            break
    r = dict(
        task=name,
        frac=frac,
        d=d,
        h=h,
        L=L,
        lr=lr,
        wd=wd,
        params=sum(p.numel() for p in m.parameters()),
        learned=first,
        steps=t,
        last=round(a, 3),
        curve=R,
        ms=(time.time() - t0) / t * 1e3,
    )
    OUT.write(json.dumps(r) + "\n")
    OUT.flush()
    print(r, flush=True)
