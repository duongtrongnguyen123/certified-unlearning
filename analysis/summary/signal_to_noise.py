"""How much of the original model can survive the unlearning step, per paper config.
signal  <= C0 * (1-gamma*lam)^T            (x_hat component after clip + T contractions; gradients ignored)
noise    = sigma * sqrt(d * sum_j (1-gamma*lam)^(2j))   (norm of accumulated Gaussian noise)
For OP: signal <= C0, noise = sigma*sqrt(d). For MC: signal <= C2 shrunk each step, but x_hat itself is
erased after step 1 (projection to C2 then noise) -- reported as C2 vs sigma*sqrt(d)."""

import math, sys

sys.path.insert(0, "image")
import importlib.util

spec = importlib.util.spec_from_file_location("cu", "image/paper_algorithms_and_baselines.py")
D = {
    "cifar10": 20042,
    "mnist": 3985,
    "tl_c10": 512 * 32 + 32 + 32 * 32 + 32 + 32 * 10 + 10,
    "tl_c100": 512 * 32 + 32 + 32 * 32 + 32 + 32 * 100 + 100,
}


def gc(lam, C1, g, C0):
    T = math.ceil(C0 / (C1 * g))
    if lam and lam * 2 * C0 / C1 > 0:
        s = math.ceil(math.log(lam * 2 * C0 / C1) / (g * lam))
        if 0 < s < T:
            T = s
    r = 1 - g * lam
    cf = r**T
    var = (2 * C0 * cf + (2 * C1 / lam) * (1 - cf)) ** 2 * g * lam * (2 - g * lam) / (2 * (1 - cf**2))
    return T, math.sqrt(var)


src = open("image/paper_algorithms_and_baselines.py").read()
ns = {}
exec(src[src.index("GC = {") : src.index("TRAIN = {")], ns)
print(f"{'ds':8s} {'B':>3s} {'method':6s} {'signal<=':>9s} {'noise':>8s} {'SNR<=':>9s}")
for ds, rows in ns["GC"].items():
    for B, (lam, C1, g, C0) in sorted(rows.items()):
        T, s = gc(lam, C1, g, C0)
        r = 1 - g * lam
        sig = C0 * r**T
        noi = s * math.sqrt(D[ds] * sum(r ** (2 * j) for j in range(T)))
        print(f"{ds:8s} {B:3d} {'GC':6s} {sig:9.3g} {noi:8.3g} {sig/noi:9.2e}")
for ds, rows in ns["OP"].items():
    for B, C0 in sorted(rows.items()):
        s = math.sqrt(2 * math.log(1.25 / 1e-5)) * 2 * C0
        print(f"{ds:8s} {B:3d} {'OP':6s} {C0:9.3g} {s*math.sqrt(D[ds]):8.3g} {C0/(s*math.sqrt(D[ds])):9.2e}")
for ds, rows in ns["MC"].items():
    for B, (C2, s, eta, lam, T) in sorted(rows.items()):
        print(f"{ds:8s} {B:3d} {'MC':6s} {C2:9.3g} {s*math.sqrt(D[ds]):8.3g} {C2/(s*math.sqrt(D[ds])):9.2e}")
