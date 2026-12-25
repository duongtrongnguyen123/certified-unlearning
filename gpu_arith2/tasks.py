import itertools, torch, torch.nn as nn, torch.nn.functional as F


def table(name, dev="cpu"):
    """returns X (n, k) operand indices, Y, number of symbols per slot, number of answers"""
    if name in ("s5", "rand"):
        P = list(itertools.permutations(range(5)))
        ix = {p: i for i, p in enumerate(P)}
        X = torch.cartesian_prod(torch.arange(120), torch.arange(120))
        Y = (
            torch.tensor([ix[tuple(P[a][P[b][i]] for i in range(5))] for a, b in X.tolist()])
            if name == "s5"
            else torch.randint(0, 120, (14400,), generator=torch.Generator().manual_seed(5))
        )
        return X.to(dev), Y.to(dev), 120, 120
    p = int(name.split("_")[1])
    r = torch.arange(p)
    if name.startswith("abc"):
        X = torch.cartesian_prod(r, r, r)
        a, b, c = X.T
        Y = (a + b) * c % p
    elif name.startswith("poly"):
        X = torch.cartesian_prod(r, r)
        a, b = X.T
        Y = (a * a + a * b + b * b) % p
    elif name.startswith("cond"):
        X = torch.cartesian_prod(r, r)
        a, b = X.T
        inv = torch.tensor([0] + [pow(int(i), -1, p) for i in r[1:]])
        Y = torch.where(b % 2 == 1, a * inv[b] % p, (a - b) % p)  # a/b if b odd, else a-b
    return X.to(dev), Y.to(dev), p, p


class Net(nn.Module):
    def __init__(s, k, V, C, d, h, L=1):
        super().__init__()
        s.e = nn.ModuleList(nn.Embedding(V, d) for _ in range(k))
        [nn.init.normal_(m.weight, std=d**-0.5) for m in s.e]
        s.h = nn.ModuleList(nn.Linear(d if i == 0 else h, h) for i in range(L))
        s.o = nn.Linear(h, C)

    def forward(s, x):
        z = sum(m(x[:, i]) for i, m in enumerate(s.e))
        for l in s.h:
            z = F.relu(l(z))
        return s.o(z)
