"""Shrink all weights by gamma: accuracy with and without biases (sklearn digits, 64-64-10 ReLU, 5 seeds)."""

import torch, torch.nn.functional as F, statistics as st
from sklearn.datasets import load_digits

torch.set_num_threads(2)
d = load_digits()
X = torch.tensor(d.data / 16.0, dtype=torch.float64)
Y = torch.tensor(d.target)
out = {}
net = lambda v, x: F.relu(x @ v[0] + v[1]) @ v[2] + v[3]
for bias in (True, False):
    for s in range(5):
        g = torch.Generator().manual_seed(s)
        q = torch.randperm(len(X), generator=g)
        tr, te = q[:1300], q[1300:]
        v = [
            (
                torch.randn(a, generator=g, dtype=torch.float64) * 0.12
                if len(a) > 1
                else torch.zeros(a, dtype=torch.float64)
            ).requires_grad_(len(a) > 1 or bias)
            for a in ((64, 64), (64,), (64, 10), (10,))
        ]
        ps = [p for p in v if p.requires_grad]
        for _ in range(3000):
            i = tr[torch.randint(len(tr), (64,), generator=g)]
            gr = torch.autograd.grad(F.cross_entropy(net(v, X[i]), Y[i]), ps)
            with torch.no_grad():
                for p, r in zip(ps, gr):
                    p -= 0.1 * (r + 5e-4 * p)
        with torch.no_grad():
            for gam in (1, 0.1, 0.01, 0.001):
                out.setdefault((bias, gam), []).append(
                    (net([p * gam for p in v], X[te]).argmax(1) == Y[te]).double().mean().item()
                )
            if s == 0 and bias:
                x = X[te[:1]]
                h = F.relu(x @ v[0] + v[1]) @ v[2]
                for gam in (1, 0.001):
                    print(
                        "gamma",
                        gam,
                        "image part spread %.2e  bias part spread %.2e"
                        % ((gam**2 * h).std(), (gam * v[3]).std()),
                    )
for k, r in out.items():
    print("biases" if k[0] else "no biases", "x%g" % k[1], "accuracy %.3f" % st.mean(r))
