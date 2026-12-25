import sys, time, torch, torch.nn.functional as F
from tasks import *

frac, sd = float(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(2)
X, Y, V, C = table("poly_59")
P = 59
n = len(Y)
q = torch.randperm(n, generator=torch.Generator().manual_seed(sd))
tr, te = q[: int(frac * n)], q[int(frac * n) :]
seen = torch.zeros(n, dtype=torch.bool)
seen[tr] = True
torch.manual_seed(sd)
m = Net(2, V, C, 128, 512, 1)
o = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=3.0, betas=(0.9, 0.98))
mir = X[te][:, 1] * P + X[te][:, 0]
diag = X[te][:, 0] == X[te][:, 1]
A, B = seen[mir] & ~diag, ~seen[mir] & ~diag
t0 = time.time()
for t in range(1, 6001):
    o.zero_grad()
    F.cross_entropy(m(X[tr]), Y[tr]).backward()
    o.step()
    if t % 500 == 0 and (time.time() - t0 > 85 or t == 6000):
        with torch.no_grad():
            ok = m(X[te]).argmax(1) == Y[te]
        print(
            f"taught {frac:.0%} seed {sd} step {t}: all unseen {ok.float().mean():.3f} | mirror (b,a) taught: {ok[A].float().mean():.3f} of {int(A.sum())} | mirror not taught: {ok[B].float().mean():.3f} of {int(B.sum())} | a=b: {ok[diag].float().mean():.3f} of {int(diag.sum())}"
        )
        break
