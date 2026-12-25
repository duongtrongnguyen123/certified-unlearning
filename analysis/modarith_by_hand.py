"""Hand-set weights for the same architecture: logits = W2 relu(W1 (Ea[a] + Eb[b]) + c1) + c2.  Checks every pair."""

import numpy as np

relu = lambda x: np.maximum(x, 0)


def check(nm, P, Ea, Eb, W1, c1, W2, c2, t):
    a, b = np.divmod(np.arange(P * P), P)
    z = relu((Ea[a] + Eb[b]) @ W1.T + c1) @ W2.T + c2
    s = np.sort(z, 1)
    print(
        f"{nm:10s} hidden neurons {len(c1):3d}  correct {np.mean(z.argmax(1) == t(a, b)):.4f} of {P*P} pairs, smallest winning margin {(s[:,-1]-s[:,-2]).min():.2f}"
    )


P = 59
n = np.arange(P)
k = np.arange(P)[:, None]
# add: s=a+b, c = s - 59*[s>=59] with [s>=59] = relu(s-58)-relu(s-59);  score_k = 2kc - k^2 = c^2 - (c-k)^2, so the best k is c
W1 = np.ones((3, 1))
c1 = np.array([0.0, -58, -59])
out = np.array([[1.0, -59, 59]])
check(
    "a+b mod 59",
    P,
    n[:, None] * 1.0,
    n[:, None] * 1.0,
    W1,
    c1,
    2 * k * out,
    -(k[:, 0] ** 2.0),
    lambda a, b: (a + b) % P,
)
# sub: b enters as (59-b) mod 59
check(
    "a-b mod 59",
    P,
    n[:, None] * 1.0,
    ((-n) % P)[:, None] * 1.0,
    W1,
    c1,
    2 * k * out,
    -(k[:, 0] ** 2.0),
    lambda a, b: (a - b) % P,
)
# mul: a*b = g^(log a + log b): add logs mod 58; zero gets a very negative log, which switches the 4th neuron (a constant 1 otherwise) off
g = 2
lg = np.zeros(P)
x = 1
for e in range(58):
    lg[x] = e
    x = x * g % P
E = np.stack([lg, (n == 0) * 1.0], 1)
big = 1e4
W1m = np.array([[1.0, 0], [1, 0], [1, 0], [0, 1]])
c1m = np.array([0.0, -57, -58, 0])
lk = lg[:, None]
W2 = np.hstack([2 * lk * np.array([[1.0, -58, 58]]), np.zeros((P, 1))])
W2[0] = [0, 0, 0, 2 * big]
c2 = -(lg**2)
c2[0] = -big
check("a*b mod 59", P, E, E, W1m, c1m, W2, c2, lambda a, b: a * b % P)
# xor: per bit, s in {0,1,2}, xor = relu(s) - 2 relu(s-1)
B = ((np.arange(64)[:, None] >> np.arange(6)) & 1) * 1.0
W1x = np.vstack([np.eye(6), np.eye(6)])
c1x = np.r_[np.zeros(6), -np.ones(6)]
S = 2 * B - 1
check("a xor b", 64, B, B, W1x, c1x, np.hstack([S, -2 * S]), -B.sum(1), lambda a, b: a ^ b)
