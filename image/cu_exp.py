"""Certified Unlearning for Neural Networks (Koloskova et al., ICML 2025) -- reproduction + controls.

PyTorch port of the paper's procedures (ref/official-code, JAX):
  * gc   : Gradient Clipping / PABI  (eq. 3), sigma & T from the released code's formulas
  * gc_t : same, sigma rescaled so the paper's own Thm A.9 certifies TRUE (1,1e-5)  (x~5.7)
  * mc   : Model Clipping / contraction coefficients (eq. 4), released-code accountant
  * op   : Output perturbation baseline (eq. 1)
  * rt   : Retrain from scratch on the retain set
  * ft   : plain fine-tune from the original model, no unlearning (upper bound, NOT certified)
Controls -- identical pipeline, but the "original model" is a FRESH UNTRAINED init (never saw data):
  * c_gc, c_mc, c_op
If c_* ~= gc/mc/op, the compute saving the paper reports is not information carried over from the
trained model, i.e. not "unlearning efficiency" at all.

Audit: many independent unlearning runs started from A(D) vs A(D\\Df); best threshold test on
several statistics -> empirical epsilon lower bound (Clopper-Pearson), plus coupled-noise shift.
"""

import os, sys, json, math, time, glob, pickle, argparse, itertools, traceback
import zlib

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

SHARD = os.environ.get("CU_SHARD", "__SHARD__")
OUT = os.environ.get("CU_OUT", "/kaggle/working")
DELTA = 1e-5
DEV = os.environ.get("CU_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
SMOKE = os.environ.get("CU_SMOKE") == "1"
SYNTH = os.environ.get("CU_SYNTH") == "1"


def h(*a):
    return zlib.crc32(repr(a).encode()) % 2**31


RHO_EPS1 = 0.030596  # rho s.t. RDP->DP conversion gives eps=1 at delta=1e-5 (analysis/theory/accountant_check.py)

# ----------------------------------------------------------------------------- data


def _find(pattern):
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        raise FileNotFoundError(pattern)
    return sorted(hits, key=len)[0]


def load_raw(name):
    """Returns (Xtrain uint8/float, ytrain, Xtest, ytest) as numpy. NCHW for images."""
    if SYNTH:
        n, c, s, k = (
            (3000, 1, 28, 10) if name == "mnist" else (3000, 3, 32, 100 if name == "cifar100" else 10)
        )
        r = np.random.RandomState(0)
        return (
            r.randint(0, 255, (n, c, s, s)).astype(np.uint8),
            r.randint(0, k, n),
            r.randint(0, 255, (n // 3, c, s, s)).astype(np.uint8),
            r.randint(0, k, n // 3),
        )
    if name == "cifar10":
        d = os.path.dirname(_find("data_batch_1"))
        xs, ys = [], []
        for i in range(1, 6):
            b = pickle.load(open(f"{d}/data_batch_{i}", "rb"), encoding="latin1")
            xs.append(b["data"])
            ys += b["labels"]
        t = pickle.load(open(f"{d}/test_batch", "rb"), encoding="latin1")
        return (
            np.concatenate(xs).reshape(-1, 3, 32, 32),
            np.array(ys),
            t["data"].reshape(-1, 3, 32, 32),
            np.array(t["labels"]),
        )
    if name == "cifar100":

        def pick(fn):
            for p in sorted(glob.glob(f"/kaggle/input/**/{fn}", recursive=True), key=len):
                if os.path.isfile(p):
                    try:
                        dd = pickle.load(open(p, "rb"), encoding="latin1")
                        if isinstance(dd, dict) and "fine_labels" in dd:
                            return dd
                    except Exception:
                        pass
            raise FileNotFoundError("cifar100 " + fn)

        tr, te = pick("train"), pick("test")
        return (
            tr["data"].reshape(-1, 3, 32, 32),
            np.array(tr["fine_labels"]),
            te["data"].reshape(-1, 3, 32, 32),
            np.array(te["fine_labels"]),
        )
    if name == "mnist":

        def rd(p):
            a = np.loadtxt(p, delimiter=",", skiprows=1, dtype=np.int64)
            return a[:, 1:].reshape(-1, 1, 28, 28).astype(np.uint8), a[:, 0]

        xtr, ytr = rd(_find("mnist_train.csv"))
        xte, yte = rd(_find("mnist_test.csv"))
        return xtr, ytr, xte, yte
    raise ValueError(name)


MEANSTD = {"cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)), "mnist": ((0.1307,), (0.3081,))}


def resnet_features(name, dev):
    """Frozen ImageNet ResNet-18 penultimate features (paper App. C), cached to OUT."""
    cache = f"{OUT}/feat_{name}.pt"
    if os.path.exists(cache):
        return torch.load(cache)
    import torchvision

    xtr, ytr, xte, yte = load_raw(name)
    m = torchvision.models.resnet18()
    if not SYNTH:
        m.load_state_dict(
            torch.load(_find("resnet18_imagenet1k_v1_tensors.pt"), map_location="cpu", weights_only=True)
        )
    m.fc = nn.Identity()
    m.eval().to(dev)
    mean = torch.tensor((0.5071, 0.4867, 0.4408), device=dev).view(1, 3, 1, 1)  # as in feature_extractor.py
    std = torch.tensor((0.2675, 0.2565, 0.2761), device=dev).view(1, 3, 1, 1)

    def feats(x):
        out = []
        with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
            for i in range(0, len(x), 500):
                b = torch.tensor(x[i : i + 500], device=dev).float() / 255.0
                b = F.interpolate(b, size=224, mode="bilinear", align_corners=False)
                out.append(m((b - mean) / std).float())
        return torch.cat(out)

    d = {"xtr": feats(xtr).cpu(), "ytr": torch.tensor(ytr), "xte": feats(xte).cpu(), "yte": torch.tensor(yte)}
    torch.save(d, cache)
    return d


class Data:
    """All splits GPU-resident. Split: 10% val, then 10% of the rest = forget (paper)."""

    def __init__(self, ds, seed, dev):
        self.ds, self.dev = ds, dev
        if ds.startswith("tl_"):
            f = resnet_features({"tl_c10": "cifar10", "tl_c100": "cifar100"}[ds.replace("_lin", "")], dev)
            xtr, ytr, xte, yte = f["xtr"], f["ytr"], f["xte"], f["yte"]
            self.img = False
        else:
            a, b, c, d_ = load_raw(RAWNAME.get(ds, ds))
            mean, std = MEANSTD[RAWNAME.get(ds, ds)]
            self.mean = torch.tensor(mean, device=dev).view(1, -1, 1, 1)
            self.std = torch.tensor(std, device=dev).view(1, -1, 1, 1)
            xtr_u8, xte_u8 = torch.tensor(a), torch.tensor(c)
            xtr = xtr_u8
            ytr, yte = torch.tensor(b), torch.tensor(d_)
            self.img = True
        self.aug = ds == "cifar10"
        self.ncls = int(ytr.max()) + 1
        g = torch.Generator().manual_seed(1000 + seed)
        perm = torch.randperm(len(xtr), generator=g)
        nval = int(len(xtr) * 0.1)
        ntr = len(xtr) - nval
        nf = int(ntr * 0.1)
        iv, itr = perm[:nval], perm[nval:]
        ifg, irt = itr[:nf], itr[nf:]
        # training pool kept compact (uint8 for images); eval splits pre-normalised
        self.pool = (xtr_u8 if self.img else xtr)[torch.cat([irt, ifg])].to(dev)
        self.ypool = ytr[torch.cat([irt, ifg])].to(dev)
        self.nr = len(irt)
        nrm = (lambda u: ((u.float() / 255.0) - self.mean) / self.std) if self.img else (lambda u: u)
        self.nrm = nrm
        self.Xf, self.Yf = nrm(self.pool[self.nr :]), self.ypool[self.nr :]
        self.Xv, self.Yv = nrm((xtr_u8 if self.img else xtr)[iv].to(dev)), ytr[iv].to(dev)
        self.Xt, self.Yt = nrm((xte_u8 if self.img else xte).to(dev)), yte.to(dev)
        self.Yr = self.ypool[: self.nr]

    def batches(self, which, bs, gen, with_idx=False):
        n = self.nr if which == "retain" else len(self.pool)
        perm = torch.randperm(n, device=self.dev, generator=gen)
        ar = torch.arange(32, device=self.dev)
        for i in range(0, n - bs + 1, bs):  # drop_last like the reference loaders
            idx = perm[i : i + bs]
            xb = self.nrm(self.pool[idx])
            if self.aug:
                xp = F.pad(xb, (4, 4, 4, 4))
                oy = torch.randint(0, 9, (bs,), device=self.dev, generator=gen)
                ox = torch.randint(0, 9, (bs,), device=self.dev, generator=gen)
                rows = (oy[:, None] + ar)[:, :, None]
                cols = (ox[:, None] + ar)[:, None, :]
                xb = xp[torch.arange(bs, device=self.dev)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
                flip = torch.rand(bs, device=self.dev, generator=gen) < 0.5
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            yield (xb, self.ypool[idx], idx) if with_idx else (xb, self.ypool[idx])

    def steps_per_epoch(self, which, bs=128):
        return (self.nr if which == "retain" else len(self.pool)) // bs


# ----------------------------------------------------------------------------- models (flax-matched init)


def _tn(w, scale):
    fan_in = w[0].numel()
    s = math.sqrt(scale / fan_in) / 0.87962566103423978
    nn.init.trunc_normal_(w, std=s, a=-2 * s, b=2 * s)


class TinyCifar(nn.Module):  # App. B CIFAR10TinykNet, 20,042 params
    def __init__(self, n):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64, n)
        for m in (self.c1, self.c2, self.fc):
            _tn(m.weight, 2.0)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.avg_pool2d(F.relu(self.c1(x)), 2)
        x = F.avg_pool2d(F.relu(self.c2(x)), 2)
        return self.fc(x.mean((2, 3)))


class TinyMnist(nn.Module):  # App. B TinyNet: 784-5-10 (3,985 params); hid != 5 is NOT from the paper
    def __init__(self, n, hid=5):
        super().__init__()
        self.a = nn.Linear(784, hid)
        self.b = nn.Linear(hid, n)
        for m in (self.a, self.b):
            _tn(m.weight, 1.0)
            nn.init.zeros_(m.bias)  # flax Dense default = lecun_normal

    def forward(self, x):
        return self.b(F.relu(self.a(x.flatten(1))))


class Head3(nn.Module):  # App. C ThreeLayerNN on 512-d ResNet-18 features
    def __init__(self, n):
        super().__init__()
        self.a = nn.Linear(512, 32)
        self.b = nn.Linear(32, 32)
        self.c = nn.Linear(32, n)
        for m in (self.a, self.b, self.c):
            _tn(m.weight, 1.0)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.c(F.relu(self.b(F.relu(self.a(x)))))


class WideCifar(nn.Module):  # ~224k params, no augmentation -> memorises; NOT from the paper
    def __init__(self, n):
        super().__init__()
        self.c1 = nn.Conv2d(3, 64, 3, padding=1)
        self.c2 = nn.Conv2d(64, 128, 3, padding=1)
        self.c3 = nn.Conv2d(128, 128, 3, padding=1)
        self.fc = nn.Linear(128, n)
        for m in (self.c1, self.c2, self.c3, self.fc):
            _tn(m.weight, 2.0)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.avg_pool2d(F.relu(self.c1(x)), 2)
        x = F.avg_pool2d(F.relu(self.c2(x)), 2)
        x = F.relu(self.c3(x))
        return self.fc(x.mean((2, 3)))


RAWNAME = {
    "cifar10w": "cifar10",
    "mnist_lin": "mnist",
    "mnist_h20": "mnist",
    "mnist_h100": "mnist",
    "mnist_h500": "mnist",
}


class Lin(nn.Module):  # convex control: multinomial logistic regression, zero init; NOT from the paper
    def __init__(self, n, din):
        super().__init__()
        self.l = nn.Linear(din, n)
        nn.init.zeros_(self.l.weight)
        nn.init.zeros_(self.l.bias)

    def forward(self, x):
        return self.l(x.flatten(1))


def make_model(ds, n):
    if ds.startswith("mnist_h"):
        return TinyMnist(n, int(ds[7:]))
    if ds.endswith("_lin"):
        return Lin(n, 784 if ds == "mnist_lin" else 512)
    return {"cifar10": TinyCifar, "mnist": TinyMnist, "cifar10w": WideCifar}.get(ds, Head3)(n)


def flat(m):
    return torch.cat([p.data.view(-1) for p in m.parameters()])


def setflat(m, v):
    i = 0
    for p in m.parameters():
        k = p.numel()
        p.data.copy_(v[i : i + k].view_as(p))
        i += k


def clip_(v, C):
    n = v.norm()
    return v * min(1.0, C / (n.item() + 1e-12))


# ----------------------------------------------------------------------------- schedules / training


def onecycle(step, total, peak, pct_start=0.3, pct_final=0.85, div=25.0, fdiv=1e4):
    """optax.linear_onecycle_schedule."""
    a, b = int(pct_start * total), int(pct_final * total)
    lo, end = peak / div, peak / div / fdiv
    if step < a:
        return lo + (peak - lo) * step / max(a, 1)
    if step < b:
        return peak + (lo - peak) * (step - a) / max(b - a, 1)
    return lo + (end - lo) * (step - b) / max(total - b, 1)


@torch.no_grad()
def evaluate(m, X, Y, per_sample=False):
    m.eval()
    losses, correct = [], 0
    for i in range(0, len(X), 1024):
        out = m(X[i : i + 1024])
        l = F.cross_entropy(out, Y[i : i + 1024], reduction="none")
        losses.append(l)
        correct += (out.argmax(1) == Y[i : i + 1024]).sum().item()
    m.train()
    L = torch.cat(losses)
    return (correct / len(X), L) if per_sample else (correct / len(X), L.mean().item())


def mia_auc(m, d):
    """Loss-threshold MIA: P(loss_forget < loss_test). 0.5 = forget set looks like unseen data."""
    _, lf = evaluate(m, d.Xf, d.Yf, True)
    _, lt = evaluate(m, d.Xt, d.Yt, True)
    lf, lt = lf.float().cpu().numpy(), lt.float().cpu().numpy()
    allv = np.concatenate([lf, lt])
    r = allv.argsort().argsort() + 1
    rf = r[: len(lf)].sum()
    auc_high = (rf - len(lf) * (len(lf) + 1) / 2) / (len(lf) * len(lt))  # P(lf > lt)
    return float(1 - auc_high)


def sgd_epochs(m, d, which, epochs, peak, wd, gen, curve=None, curve_every=1):
    """SGD (no momentum), coupled L2 wd, linear one-cycle over `epochs`. Records per-epoch val acc."""
    spe = d.steps_per_epoch(which)
    total = spe * epochs
    step = 0
    for ep in range(epochs):
        for xb, yb in d.batches(which, 128, gen):
            lr = onecycle(step, total, peak)
            loss = F.cross_entropy(m(xb), yb)
            gr = torch.autograd.grad(loss, list(m.parameters()))
            with torch.no_grad():
                for p, g in zip(m.parameters(), gr):
                    p.add_(g + wd * p, alpha=-lr)
            step += 1
        if curve is not None and ((ep + 1) % curve_every == 0 or ep == epochs - 1):
            curve.append((ep + 1, evaluate(m, d.Xv, d.Yv)[0]))
    return m


# ----------------------------------------------------------------------------- accountants (ports of released code)


def gc_T_sigma(lam, C1, g, C0, eps_r=1.0):
    T = math.ceil(C0 / (C1 * g))
    if lam:
        s = math.ceil(math.log(lam * 2 * C0 / C1) / (g * lam)) if lam * 2 * C0 / C1 > 0 else 0
        if 0 < s < T:
            T = s
    diam = 2 * C0
    if lam:
        r = 1 - g * lam
        cf = r**T
        var = (
            (diam * cf + (2 * C1 / lam) * (1 - cf)) ** 2 * g * lam * (2 - g * lam) / (2 * eps_r * (1 - cf**2))
        )
    else:
        var = (diam + 2 * C1 * g * T) ** 2 / (4 * eps_r * T)
    return T, math.sqrt(var)


def gc_rho(lam, C1, g, C0, T, sigma):
    r = 1 - g * lam
    j = np.arange(T)
    B = r**T * 2 * C0 + np.sum(r**j * 2 * g * C1)
    S = np.sum(r ** (2 * j))
    return 0.5 * B**2 / (sigma**2 * S)


def _Q(x):
    return 0.5 * math.erfc(x / math.sqrt(2))


def theta(eps, r):
    return _Q(eps / r - r / 2) - math.exp(eps) * _Q(eps / r + r / 2)


def mc_T(C2, sigma, eps=1.0, delta=DELTA, maxT=10000):
    dc, T = 1.0, 0  # init_sigma = 0 -> delta_0 = 1 (released configs)
    while dc > delta and T < maxT:
        et = math.log(1 + (math.exp(eps) - 1) / dc)
        dc *= theta(et, 2 * C2 / sigma)
        T += 1
    return T


# ----------------------------------------------------------------------------- unlearning procedures


def gen_for(seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    return g


def run_gc(m, d, lam, C1, g, C0, T, sigma, gen):
    v = clip_(flat(m), C0)
    setflat(m, v)
    it = itertools.chain.from_iterable(d.batches("retain", 128, gen) for _ in itertools.count())
    for t in range(T):
        xb, yb = next(it)
        gr = torch.autograd.grad(F.cross_entropy(m(xb), yb), list(m.parameters()))
        gv = clip_(torch.cat([x.reshape(-1) for x in gr]), C1)
        v = flat(m)
        v = v - g * (gv + lam * v)
        v = v + sigma * torch.randn(v.shape, device=v.device, generator=gen)
        setflat(m, v)
    return m


def run_mc(m, d, C2, sigma, eta, lam, T, gen, C0=30.0):
    setflat(m, clip_(flat(m), C0))
    it = itertools.chain.from_iterable(d.batches("retain", 128, gen) for _ in itertools.count())
    for t in range(T):
        xb, yb = next(it)
        gr = torch.autograd.grad(F.cross_entropy(m(xb), yb), list(m.parameters()))
        gv = torch.cat([x.reshape(-1) for x in gr])
        v = flat(m)
        v = clip_(v - eta * (gv + lam * v), C2)
        v = v + sigma * torch.randn(v.shape, device=v.device, generator=gen)
        setflat(m, v)
    return m


def run_op(m, C0, gen, eps=1.0):
    sig = math.sqrt(2 * math.log(1.25 / DELTA)) * 2 * C0 / eps
    v = clip_(flat(m), C0)
    setflat(m, v + sig * torch.randn(v.shape, device=v.device, generator=gen))
    return m, sig


# ----------------------------------------------------------------------------- hyper-parameter tables (paper App. B/C)
# GC rows: budget -> (lam, C1, gamma, C0);  MC rows: budget -> (C2, sigma, eta, lam, T_table);  OP: budget -> C0
GC = {
    "cifar10": {
        1: (200, 100, 1e-3, 0.1),
        4: (50, 10, 1e-2, 1.0),
        7: (50, 10, 1e-2, 20),
        10: (50, 100, 1e-4, 0.1),
        16: (50, 10, 1e-3, 0.1),
        25: (500, 100, 1e-3, 1.0),
        34: (50, 1, 1e-3, 1.0),
        49: (1, 10, 1e-2, 0.1),
    },
    "mnist": {
        b: ((750, 10, 1e-4, 0.01) if b in (2, 3, 4, 6) else (10, 100, 1e-4, 0.01)) for b in range(1, 11)
    },
    "tl_c10": {
        1: (500, 100, 1e-3, 0.01),
        4: (100, 10, 1e-4, 0.01),
        7: (0.5, 1, 1e-3, 0.01),
        10: (0.5, 10, 1e-4, 0.01),
        16: (10, 10, 1e-3, 0.01),
        25: (10, 10, 1e-3, 0.01),
        34: (10, 1, 1e-2, 0.01),
        49: (0.5, 10, 1e-3, 0.01),
    },
    "tl_c100": {
        1: (500, 100, 1e-3, 0.01),
        4: (0.5, 1, 1e-3, 0.01),
        7: (10, 1, 1e-3, 0.01),
        10: (10, 0.1, 1e-2, 0.1),
        16: (100, 1, 1e-3, 0.1),
        25: (100, 1, 1e-3, 0.1),
        34: (0.5, 10, 1e-4, 0.01),
        49: (500, 10, 1e-3, 1.0),
    },
}
MC = {
    "cifar10": {
        1: (0.2, 0.2, 1e-2, 100, 6),
        4: (0.5, 0.5, 1e-3, 10, 6),
        7: (0.5, 0.5, 1e-3, 10, 6),
        10: (0.625, 0.5, 1e-4, 100, 9),
        16: (0.625, 0.5, 1e-4, 0, 9),
        25: (0.625, 0.5, 1e-4, 10, 9),
        34: (0.975, 0.5, 1e-4, 10, 36),
        49: (0.5, 0.5, 1e-2, 100, 6),
    },
    "mnist": {
        1: (0.001, 0.01, 1e-4, 900, 1),
        2: (0.001, 0.01, 1e-4, 900, 1),
        3: (0.001, 0.01, 1e-4, 900, 1),
        4: (0.001, 0.01, 1e-4, 500, 1),
        5: (0.001, 0.01, 1e-2, 0.01, 1),
        6: (0.01, 0.01, 1e-3, 900, 6),
        7: (0.001, 0.01, 1e-3, 10, 1),
        8: (0.001, 0.01, 1e-2, 900, 1),
        9: (0.001, 0.01, 1e-4, 10, 1),
        10: (0.001, 0.01, 1e-3, 10, 1),
    },
}
OP = {
    "cifar10": {1: 1.0, 4: 0.1, 7: 0.1, 10: 0.1, 16: 0.1, 25: 0.1, 34: 0.1, 49: 0.01},
    "mnist": {b: 0.01 for b in range(1, 11)},
}
for _t in (GC, MC, OP):
    _t["cifar10w"] = _t["cifar10"]
    for _k in ("mnist", "tl_c10", "tl_c100"):
        if _k in _t:
            _t[_k + "_lin"] = _t[_k]
TRAIN = {
    "mnist_h20": (30, 0.06),
    "mnist_h100": (30, 0.06),
    "mnist_h500": (30, 0.06),
    "mnist_lin": (30, 0.06),
    "tl_c10_lin": (100, 0.1),
    "tl_c100_lin": (100, 0.1),
    "cifar10w": (100, 0.1),
    "cifar10": (100, 0.1),
    "mnist": (30, 0.06),
    "tl_c10": (100, 0.1),
    "tl_c100": (100, 0.1),
}  # epochs, peak lr
POST_LR, WD = 0.06, 5e-4
if SMOKE:
    TRAIN = {k: (1, v[1]) for k, v in TRAIN.items()}

# ----------------------------------------------------------------------------- jobs


def base_path(ds, seed, which):
    return f"{OUT}/base_{ds}_s{seed}_{which}.pt"


def job_base(ds, seed, which, d):
    torch.manual_seed(seed * 7 + (which == "retain"))
    m = make_model(ds, d.ncls).to(DEV)
    ep, lr = TRAIN[ds]
    curve = []
    sgd_epochs(
        m,
        d,
        "all" if which == "full" else "retain",
        ep,
        lr,
        WD,
        gen_for(seed * 11 + (which == "retain")),
        curve,
        10,
    )
    torch.save(m.state_dict(), base_path(ds, seed, which))
    va = evaluate(m, d.Xv, d.Yv)[0]
    te = evaluate(m, d.Xt, d.Yt)[0]
    fa = evaluate(m, d.Xf, d.Yf)[0]
    return dict(
        kind="base",
        ds=ds,
        seed=seed,
        which=which,
        val=va,
        test=te,
        forget=fa,
        mia=mia_auc(m, d),
        norm=flat(m).norm().item(),
        nparams=flat(m).numel(),
        curve=curve,
    )


def load_base(ds, seed, which, d):
    m = make_model(ds, d.ncls).to(DEV)
    m.load_state_dict(torch.load(base_path(ds, seed, which)))
    return m


def fresh(ds, d, seed):
    torch.manual_seed(10_000 + seed)
    return make_model(ds, d.ncls).to(DEV)


def job_budget(ds, seed, method, B, d, extra=None):
    """One point of the accuracy-vs-compute-budget curve (paper Fig. 1/3, Table 2)."""
    extra = extra or {}
    ntr = B
    m0 = method
    if "%" in method:
        method, e_ = method.split("%")
        ntr = int(e_)  # "gc@0.1%50": budget-B hyper-parameters, one 50-epoch run, accuracy logged every epoch
    gen = gen_for(h(ds, seed, m0, B))
    post_lr = POST_LR
    if "@" in method:  # e.g. "rt@0.2": same method, different fine-tune peak LR
        base_m, lr_s = method.split("@")
        post_lr = float(lr_s)
    else:
        base_m = method
    scale = None
    if base_m.startswith("rts"):  # "rts0.3": retrain from an init scaled by 0.3 (exact unlearning, eps=0)
        scale = float(base_m[3:])
        base_m = "rt"
    gstd = None
    nmatch = False
    if base_m.startswith(
        "gs"
    ):  # "gs0.1": i.i.d. Gaussian init with std 0.1 on every parameter, then retrain (eps=0)
        gstd = float(base_m[2:])
        base_m = "gi"
    if (
        base_m == "rtn"
    ):  # default init rescaled to the norm of the GradClip-scale Gaussian init, then retrain (eps=0)
        nmatch = True
        base_m = "gi"
    ctrl = base_m.startswith("c_")
    rstart = base_m.startswith(
        "r_"
    )  # start from the model trained WITHOUT the forget set (the certifying algorithm)
    core = base_m[2:] if (ctrl or rstart) else base_m
    m = (
        fresh(ds, d, seed)
        if (ctrl or core in ("rt", "gi"))
        else load_base(ds, seed, "retain" if rstart else "full", d)
    )
    if scale is not None:
        setflat(m, flat(m) * scale)
    x_hat = flat(m).clone()
    info = dict(kind="budget", ds=ds, seed=seed, method=m0, B=B)
    nk = 1.0
    if core.startswith("gcn"):  # "gcn30": GradClip with the paper's sigma divided by 30 (weaker guarantee)
        nk = float(core[3:])
        core = "gc"
    if core in ("gc", "gc_t"):
        lam, C1, g, C0 = GC[ds][B]
        T, s = gc_T_sigma(lam, C1, g, C0)
        s = s / nk
        info["noise_div"] = nk
        if core == "gc_t":
            s = s * math.sqrt(gc_rho(lam, C1, g, C0, T, s) / RHO_EPS1)
        info.update(lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s, rho=float(gc_rho(lam, C1, g, C0, T, s)))
        run_gc(m, d, lam, C1, g, C0, T, s, gen)
    elif (
        core == "gi"
    ):  # no unlearning at all: isotropic Gaussian init with GradClip's stationary noise scale, then retrain
        lam, C1, g, C0 = GC[ds][B]
        T, s = gc_T_sigma(lam, C1, g, C0)
        std = s * math.sqrt(sum((1 - g * lam) ** (2 * j) for j in range(T)))
        v = flat(m)
        std = gstd if gstd is not None else std
        if nmatch:
            setflat(m, v * (std * math.sqrt(v.numel()) / v.norm()))
        else:
            setflat(m, std * torch.randn(v.shape, device=v.device, generator=gen))
        info.update(init_std=std, T=T)
    elif core == "mc":
        C2, s, eta, lam, Ttab = MC[ds][B]
        T = mc_T(C2, s)
        info.update(C2=C2, sigma=s, eta=eta, lam=lam, T=T, T_table=Ttab)
        run_mc(m, d, C2, s, eta, lam, T, gen)
    elif core == "op":
        C0 = OP[ds][B]
        _, s = run_op(m, C0, gen)
        info.update(C0=C0, sigma=s)
    elif core in ("rt", "ft"):
        pass
    v = flat(m)
    info.update(
        post_unlearn_val=evaluate(m, d.Xv, d.Yv)[0],
        post_unlearn_norm=v.norm().item(),
        cos_to_orig=torch.nn.functional.cosine_similarity(v, x_hat, 0).item(),
    )
    curve = []
    info["post_lr"] = post_lr
    sgd_epochs(m, d, "retain", ntr, post_lr, WD, gen, curve, 1 if ntr != B else max(1, B // 10))
    info.update(
        val=evaluate(m, d.Xv, d.Yv)[0],
        test=evaluate(m, d.Xt, d.Yt)[0],
        forget=evaluate(m, d.Xf, d.Yf)[0],
        mia=mia_auc(m, d),
        curve=curve,
    )
    return info


def job_audit(ds, seed, cfg_name, cfg, R, d):
    """Empirical privacy audit of the unlearning map U (before fine-tuning; fine-tuning is post-processing)."""
    mF = load_base(ds, seed, "full", d)
    mR = load_base(ds, seed, "retain", d)
    xF, xR = flat(mF).clone(), flat(mR).clone()
    kind = cfg["kind"]
    if kind == "gc":
        u = clip_(xF, cfg["C0"]) - clip_(xR, cfg["C0"])
    else:
        u = clip_(xF, 30.0) - clip_(xR, 30.0)
    u_dir = u / (u.norm() + 1e-12)
    Xa, Ya = d.Xf[:2000], d.Yf[:2000]
    stats = {"proj": [[], []], "floss": [[], []], "facc": [[], []]}
    m = make_model(ds, d.ncls).to(DEV)

    def U(start, s):
        setflat(m, start)
        g = gen_for(s)
        if kind == "gc":
            run_gc(m, d, cfg["lam"], cfg["C1"], cfg["gamma"], cfg["C0"], cfg["T"], cfg["sigma"], g)
        else:
            run_mc(m, d, cfg["C2"], cfg["sigma"], cfg["eta"], cfg["lam"], cfg["T"], g)
        return flat(m).clone()

    t0 = time.time()
    for r in range(R):
        for side, start in enumerate((xF, xR)):
            v = U(start, 1_000_000 * (side + 1) + r)  # independent noise per run
            setflat(m, v)
            acc, L = evaluate(m, Xa, Ya)
            stats["proj"][side].append(torch.dot(v, u_dir).item())
            stats["floss"][side].append(L)
            stats["facc"][side].append(acc)
    # coupled: same noise & batches from both starts -> realised shift vs the analysis' worst case
    shifts = []
    for r in range(20):
        a = U(xF, 77_000 + r)
        b = U(xR, 77_000 + r)
        shifts.append((a - b).norm().item())
    res = dict(
        kind="audit",
        ds=ds,
        seed=seed,
        cfg=cfg_name,
        R=R,
        secs=time.time() - t0,
        start_dist=(xF - xR).norm().item(),
        clipped_start_dist=u.norm().item(),
        coupled_shift_mean=float(np.mean(shifts)),
        coupled_shift_max=float(np.max(shifts)),
        **{f"cfg_{k}": v for k, v in cfg.items()},
    )
    for k, (a, b) in stats.items():
        res[f"eps_lb_{k}"], res[f"thr_{k}"] = eps_lower_bound(np.array(a), np.array(b))
        res[f"mean_{k}"] = (float(np.mean(a)), float(np.mean(b)), float(np.std(a)), float(np.std(b)))
    return res


def eps_lower_bound(a, b, delta=DELTA, conf=0.05):
    """Best one-sided threshold test, both directions; eps_lb = log((TPR_lo - delta)/FPR_hi) (Clopper-Pearson)."""
    from scipy.stats import beta

    best, bt = 0.0, None
    vals = np.unique(np.concatenate([a, b]))
    for direction in (1, -1):
        for t in np.quantile(vals, np.linspace(0.01, 0.99, 99)):
            tp = int(np.sum(direction * a > direction * t))
            fp = int(np.sum(direction * b > direction * t))
            n = len(a)
            tpr_lo = beta.ppf(conf / 2, tp, n - tp + 1) if tp > 0 else 0.0
            fpr_hi = beta.ppf(1 - conf / 2, fp + 1, n - fp) if fp < n else 1.0
            if tpr_lo - delta > 0 and fpr_hi > 0:
                e = math.log((tpr_lo - delta) / fpr_hi)
                if e > best:
                    best, bt = e, (direction, float(t))
    return best, bt


# ----------------------------------------------------------------------------- shard plans

BUD = {
    "cifar10": [1, 4, 7, 10, 16, 25, 34, 49],
    "mnist": [1, 2, 3, 4, 6, 8, 10],
    "tl_c10": [1, 4, 7, 10, 16, 25, 34, 49],
    "tl_c100": [1, 4, 7, 10, 16, 25, 34, 49],
}
METHODS = {
    "cifar10": ["rt", "gc", "gc_t", "mc", "op", "ft", "c_gc", "c_mc", "c_op"],
    "mnist": ["rt", "gc", "gc_t", "mc", "op", "ft", "c_gc", "c_mc", "c_op"],
    "tl_c10": ["rt", "gc", "gc_t", "ft", "c_gc"],
    "tl_c100": ["rt", "gc", "gc_t", "ft", "c_gc"],
}


def audit_cfgs(ds):
    out = {}
    if ds == "cifar10":
        for B in (7, 25, 49):
            lam, C1, g, C0 = GC[ds][B]
            T, s = gc_T_sigma(lam, C1, g, C0)
            out[f"gc_B{B}"] = dict(kind="gc", lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s)
        lam, C1, g, C0 = GC[ds][7]
        T, s = gc_T_sigma(lam, C1, g, C0)
        out["gc_B7_noise/30"] = dict(
            kind="gc", lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s / 30
        )  # positive control
        out["gc_B7_noise/300"] = dict(kind="gc", lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s / 300)
        for B in (1, 34):
            C2, s, eta, lam, _ = MC[ds][B]
            out[f"mc_B{B}"] = dict(kind="mc", C2=C2, sigma=s, eta=eta, lam=lam, T=mc_T(C2, s))
        C2, s, eta, lam, _ = MC[ds][34]
        out["mc_B34_noise/30"] = dict(kind="mc", C2=C2, sigma=s / 30, eta=eta, lam=lam, T=mc_T(C2, s))
    if ds == "mnist":
        for B in (1, 2):
            lam, C1, g, C0 = GC[ds][B]
            T, s = gc_T_sigma(lam, C1, g, C0)
            out[f"gc_B{B}"] = dict(kind="gc", lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s)
            out[f"gc_B{B}_noise/30"] = dict(kind="gc", lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s / 30)
        C2, s, eta, lam, _ = MC[ds][6]
        out["mc_B6"] = dict(kind="mc", C2=C2, sigma=s, eta=eta, lam=lam, T=mc_T(C2, s))
    return out


def audit_cfgs2(ds):
    """MNIST GradClip at the paper's sigma divided by k: measured leakage vs the corrected certificate."""
    out = {}
    for B in (1, 2):
        lam, C1, g, C0 = GC[ds][B]
        T, s = gc_T_sigma(lam, C1, g, C0)
        for k in (1, 2, 3, 5, 10, 30):
            out[f"gc_B{B}_noise/{k}"] = dict(kind="gc", lam=lam, C1=C1, gamma=g, C0=C0, T=T, sigma=s / k)
    return out


def c0_sweep_jobs(seed):
    """How much of x_hat survives as a function of the init clip C0 (Fig-2 config, code sigma)."""
    jobs = []
    for C0 in (0.1, 1, 20, 100, 1000):
        for B in (4, 16):
            for ctrl in (False, True):
                jobs.append(("c0sweep", "cifar10", seed, dict(C0=C0, B=B, ctrl=ctrl)))
    return jobs


def job_c0sweep(ds, seed, p, d):
    lam, C1, g = 50, 10, 1e-2
    T, s = gc_T_sigma(lam, C1, g, p["C0"])
    m = fresh(ds, d, seed) if p["ctrl"] else load_base(ds, seed, "full", d)
    x_hat = flat(m).clone()
    gen = gen_for(h("c0", seed, p["C0"], p["B"], p["ctrl"]))
    run_gc(m, d, lam, C1, g, p["C0"], T, s, gen)
    v = flat(m)
    r = dict(
        kind="c0sweep",
        ds=ds,
        seed=seed,
        **p,
        T=T,
        sigma=s,
        post_unlearn_val=evaluate(m, d.Xv, d.Yv)[0],
        cos_to_orig=F.cosine_similarity(v, x_hat, 0).item(),
        post_unlearn_norm=v.norm().item(),
    )
    curve = []
    sgd_epochs(m, d, "retain", p["B"], POST_LR, WD, gen, curve, 1)
    r.update(val=evaluate(m, d.Xv, d.Yv)[0], test=evaluate(m, d.Xt, d.Yt)[0], mia=mia_auc(m, d), curve=curve)
    return r


def job_stab(ds, seed, f, d):
    """Algorithmic stability of the paper's training recipe: train on D and on D minus the last f-fraction of the pool with
    IDENTICAL init, batch order and augmentation (forget samples masked out of the batch mean). Delta = ||x_D - x_R|| is the
    real sensitivity an assumption-based certificate could exploit. f=0 -> two identical runs (GPU nondeterminism floor).
    Then 'oracle' output perturbation: Gaussian noise calibrated to the MEASURED Delta instead of the worst case 2*C0.
    """
    spec = f
    wd = WD
    ep, lr = TRAIN[ds]
    off = 0
    if isinstance(f, (tuple, list)):  # (f, epochs, lr, wd): recipe variant; None keeps the default
        off = f[4] if len(f) > 4 else 0  # which single sample to remove (offset from the end of the pool)
        f, e2, l2, w2 = f[:4]
        ep = e2 or ep
        lr = l2 or lr
        wd = WD if w2 is None else w2
        if SMOKE:
            ep = 1
    N = len(d.pool)
    k = int(f) if f >= 1 else int(round(f * N))  # f >= 1 means an absolute number of samples
    snaps, traj = [], []

    def train(mask):
        torch.manual_seed(seed * 13 + 5)
        m = make_model(ds, d.ncls).to(DEV)
        gen = gen_for(seed * 17 + 3)
        spe = d.steps_per_epoch("all")
        total = spe * ep
        step = 0
        for _ in range(ep):
            for xb, yb, idx in d.batches("all", 128, gen, with_idx=True):
                l = F.cross_entropy(m(xb), yb, reduction="none")
                if mask:
                    w = ((idx < N - k - off) | (idx >= N - off)).float()
                    loss = (l * w).sum() / w.sum().clamp(min=1.0)
                else:
                    loss = l.mean()
                gr = torch.autograd.grad(loss, list(m.parameters()))
                cur = onecycle(step, total, lr)
                with torch.no_grad():
                    for p, g in zip(m.parameters(), gr):
                        p.add_(g + wd * p, alpha=-cur)
                step += 1
            if mask is None:
                snaps.append(flat(m).clone())
            else:
                v = flat(m)
                traj.append(((v - snaps[len(traj)]).norm().item(), v.norm().item()))
        return m

    mD = train(None)
    xD = flat(mD).clone()
    accD = evaluate(mD, d.Xt, d.Yt)[0]
    mR = train(k > 0)
    xR = flat(mR).clone()
    accR = evaluate(mR, d.Xt, d.Yt)[0]
    with torch.no_grad():
        mD.eval()
        mR.eval()
        disagree = sum(
            (mD(d.Xt[i : i + 1024]).argmax(1) != mR(d.Xt[i : i + 1024]).argmax(1)).sum().item()
            for i in range(0, len(d.Xt), 1024)
        ) / len(d.Xt)
        mD.train()
        mR.train()
    delta = (xD - xR).norm().item()
    dim = xD.numel()
    per_layer = []
    i = 0
    for p in mD.parameters():
        n = p.numel()
        per_layer.append(((xD[i : i + n] - xR[i : i + n]).norm().item(), xD[i : i + n].norm().item()))
        i += n
    res = dict(
        kind="stab",
        ds=ds,
        seed=seed,
        f=f,
        k=k,
        spec=spec,
        ep=ep,
        lr=lr,
        wd=wd,
        traj=traj,
        disagree=disagree,
        delta=delta,
        norm_D=xD.norm().item(),
        acc_D=accD,
        acc_R=accR,
        dim=dim,
        per_layer=per_layer,
        oracle=[],
    )
    if k > 0:
        for eps in (1.0, 10.0):
            sig = delta * math.sqrt(2 * math.log(1.25 / DELTA)) / eps
            for B in (0, 1, 4):
                gen = gen_for(h("stab", ds, seed, f, eps, B))
                setflat(mD, xD + sig * torch.randn(xD.shape, device=xD.device, generator=gen))
                v0 = evaluate(mD, d.Xv, d.Yv)[0]
                if B:
                    sgd_epochs(mD, d, "retain", B, POST_LR, wd, gen)
                res["oracle"].append(
                    dict(
                        eps=eps,
                        B=B,
                        sigma=sig,
                        snr=xD.norm().item() / (sig * math.sqrt(dim)),
                        val_after_noise=v0,
                        test=evaluate(mD, d.Xt, d.Yt)[0],
                    )
                )
    return res


def ag_sigma(delta_dist, eps, dlt=DELTA):
    """Analytic Gaussian mechanism (Balle & Wang 2018): smallest sigma giving (eps, dlt)-DP at L2 sensitivity delta_dist."""
    Phi = lambda z: 0.5 * math.erfc(-z / math.sqrt(2))
    f = lambda mu: Phi(mu / 2 - eps / mu) - math.exp(eps) * Phi(-mu / 2 - eps / mu)
    lo, hi = 1e-9, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= dlt else (lo, mid)
    return delta_dist / lo


def job_cert(ds, seed, p, d):
    """Provably certified unlearning for L2-regularised multinomial logistic regression (convex control; NOT in the paper).
    Inputs are row-normalised (||x|| <= 1), so with a bias the per-sample gradient norm is <= G = 2 and the loss is 1-smooth.
    Coupled SGD on D and on D with the forget samples masked out is then (1 - lr*wd)-contractive per step, and each batch
    holding k_t forget samples adds at most lr * 2G k_t / b:   d <- (1 - lr*wd) d + lr * 2G k_t / b.
    The bound uses only WHERE the forget samples sit in the public batch order, not their content.
    Unlearning = Gaussian noise calibrated to that bound (analytic Gaussian mechanism), then optional fine-tuning on retain.
    """
    mode = p[3] if len(p) > 3 else "rand"
    k, wd, lr = p[:3]
    ep = TRAIN[ds][0]
    b = 128
    G = 2.0
    if SMOKE:
        ep = 1
    nz = lambda X: (lambda Z: Z / Z.norm(dim=1, keepdim=True).clamp(min=1e-8))(X.flatten(1).float())
    X = nz(d.nrm(d.pool))
    Y = d.ypool
    N = len(X)
    k = min(int(k), N - d.nr) if k >= 1 else int(round(k * N))
    Xv, Xt = nz(d.Xv), nz(d.Xt)
    if mode == "cls" and k > 0:  # adversarially aligned forget set: all k forget samples from class 0
        c0 = torch.nonzero(Y == 0).flatten()
        k = min(k, len(c0))
        pick = c0[-k:]
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[pick] = False
        ordr = torch.cat([torch.nonzero(keep).flatten(), pick])
        X, Y = X[ordr], Y[ordr]
    assert lr <= 2.0 / (1.0 + 2 * wd)
    acc = lambda W, bb, A, T: ((A @ W.t() + bb).argmax(1) == T).float().mean().item()

    def train(mask, n_ep=ep, peak=lr, init=None, retain_only=False, gseed=0):
        W = torch.zeros(d.ncls, X.shape[1], device=X.device)
        bb = torch.zeros(d.ncls, device=X.device)
        if init is not None:
            W, bb = init[0].clone(), init[1].clone()
        gen = gen_for(seed * 17 + 3 + gseed)
        n = d.nr if retain_only else N
        total = (n // b) * n_ep
        step = 0
        bound = 0.0
        replay = 0.0
        gn = []
        for _ in range(n_ep):
            perm = torch.randperm(n, device=X.device, generator=gen)
            for i in range(0, n - b + 1, b):
                idx = perm[i : i + b]
                xb = X[idx]
                yb = Y[idx]
                r = torch.softmax(xb @ W.t() + bb, 1)
                r[torch.arange(b, device=X.device), yb] -= 1.0
                fg = (idx >= N - k) if k > 0 else torch.zeros(b, dtype=torch.bool, device=X.device)
                kt = int(fg.sum().item())
                if mask:
                    w = (~fg).float()
                    r = r * w[:, None]
                    den = max(b - kt, 1)
                else:
                    den = b
                cur = onecycle(step, total, peak)
                if (
                    kt > 0 and not mask and not retain_only
                ):  # exact one-step effect of the deletion at the D iterate
                    rm = r * (~fg).float()[:, None]
                    dW = rm.t() @ xb / max(b - kt, 1) - r.t() @ xb / b
                    db = rm.sum(0) / max(b - kt, 1) - r.sum(0) / b
                    u = math.sqrt(dW.pow(2).sum().item() + db.pow(2).sum().item())
                    rf = r[fg]
                    gn.append((rf.norm(dim=1) * (xb[fg].pow(2).sum(1) + 1).sqrt()).mean().item())
                else:
                    u = 0.0
                replay = (1 - cur * wd) * replay + cur * u
                W = W - cur * (r.t() @ xb / den + wd * W)
                bb = bb - cur * (r.sum(0) / den + wd * bb)
                bound = (1 - cur * wd) * bound + cur * 2 * G * kt / b
                step += 1
        return W, bb, bound, replay, (sum(gn) / len(gn) if gn else 0.0)

    WD_, bD, bound, replay, gmean = train(False)
    WR, bR = train(True)[:2]
    vec = lambda W, bb: torch.cat([W.reshape(-1), bb])
    xD = vec(WD_, bD)
    true = (xD - vec(WR, bR)).norm().item()
    dim = xD.numel()
    res = dict(
        kind="cert",
        ds=ds,
        seed=seed,
        k=k,
        wd=wd,
        lr=lr,
        ep=ep,
        dim=dim,
        norm=xD.norm().item(),
        delta_true=true,
        mode=mode,
        delta_replay=replay,
        forget_grad_norm=gmean,
        delta_bound=bound,
        acc_D=acc(WD_, bD, Xt, d.Yt),
        acc_R=acc(WR, bR, Xt, d.Yt),
        runs=[],
    )
    W1, b1 = train(False, n_ep=1, retain_only=True, gseed=99)[:2]
    res["retrain_1ep"] = acc(W1, b1, Xt, d.Yt)
    if k > 0:
        for which, dist in (("bound", bound), ("replay", replay), ("measured", true)):
            for eps in (0.1, 1.0, 10.0):
                sig = ag_sigma(dist, eps)
                gen = gen_for(h("cert", ds, seed, k, wd, eps, which))
                Wn = WD_ + sig * torch.randn(WD_.shape, device=X.device, generator=gen)
                bn = bD + sig * torch.randn(bD.shape, device=X.device, generator=gen)
                Wf, bf = train(False, n_ep=1, peak=lr, init=(Wn, bn), retain_only=True, gseed=7)[:2]
                res["runs"].append(
                    dict(
                        which=which,
                        eps=eps,
                        sigma=sig,
                        snr=res["norm"] / (sig * math.sqrt(dim)),
                        test_noise=acc(Wn, bn, Xt, d.Yt),
                        test_ft1=acc(Wf, bf, Xt, d.Yt),
                    )
                )
    return res


def job_guo(ds, seed, p, d):
    """Certified removal baseline (Guo et al. 2020): one-vs-rest logistic regression trained to optimality with a random
    linear term b.W (objective perturbation, b ~ N(0, sig^2)), removal = one Newton step, certificate from the gradient
    residual norm beta:  eps = c * beta / sig,  c = sqrt(2 ln(1.5/delta)).  Loss = sum_i l(y_i w.x_i) + lam*n/2 |w|^2 + b.w.
    We record the data-dependent bound (Cor. 1), the worst-case bound (Thm. 1, batch form) and the true residual.
    """
    lam, sig = p[:2]
    nsteps = p[2] if len(p) > 2 else 1
    C = d.ncls
    gamma = 0.25
    cc = math.sqrt(2 * math.log(1.5 / DELTA))
    F64 = torch.float64

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    Yo = 2 * F.one_hot(Yi, C).double() - 1
    gen = gen_for(h("guo", ds, seed, lam, sig))
    Bn = sig * torch.randn(dim, C, device=X.device, generator=gen, dtype=torch.float32).double()

    def obj(Xs, Ys, B, W):
        return F.softplus(-Ys * (Xs @ W)).sum() + lam * len(Xs) / 2 * W.pow(2).sum() + (B * W).sum()

    def grad(Xs, Ys, B, W):
        return Xs.t() @ (-Ys * torch.sigmoid(-Ys * (Xs @ W))) + lam * len(Xs) * W + B

    def fit(Xs, Ys, B, W0=None):
        W = (torch.zeros(dim, C, device=X.device, dtype=F64) if W0 is None else W0.clone()).requires_grad_(
            True
        )
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=60 if SMOKE else 1500,
            tolerance_grad=1e-9,
            tolerance_change=1e-14,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            l = obj(Xs, Ys, B, W)
            l.backward()
            return l

        opt.step(closure)
        return W.detach()

    acc = lambda W, A, T: ((A @ W).argmax(1) == T).float().mean().item()
    W = fit(X, Yo, Bn)
    W0 = fit(X, Yo, torch.zeros_like(Bn))
    res = dict(
        kind="guo",
        ds=ds,
        seed=seed,
        lam=lam,
        sig=sig,
        n=N,
        dim=dim * C,
        norm=W.norm().item(),
        acc_D=acc(W, Xt, d.Yt),
        acc_clean=acc(W0, Xt, d.Yt),
        opt_res=grad(X, Yo, Bn, W).norm().item(),
        runs=[],
    )
    ks = [1, 10] if SMOKE else [1, 10, 54, 540, 2000, int(round(0.1 * N))]
    for mode in ("rand", "cls"):
        for k in ks:
            if mode == "cls":
                c0 = torch.nonzero(Yi == 0).flatten()
                k = min(k, len(c0))
                fi = c0[-k:]
            else:
                fi = torch.arange(N - k, N, device=X.device)
            keep = torch.ones(N, dtype=torch.bool, device=X.device)
            keep[fi] = False
            Xr, Yr, Xf, Yf = X[keep], Yo[keep], X[fi], Yo[fi]
            n2 = N - k
            Delta = Xf.t() @ (-Yf * torch.sigmoid(-Yf * (Xf @ W))) + lam * k * W
            S = torch.sigmoid(Xr @ W)
            S = S * (1 - S)
            step = torch.zeros_like(W)
            I = torch.eye(dim, device=X.device, dtype=F64)
            for c in range(C):
                H = Xr.t() @ (Xr * S[:, c : c + 1]) + lam * n2 * I
                step[:, c] = torch.linalg.solve(H, Delta[:, c])
            W2 = W + step
            xop = math.sqrt(torch.linalg.eigvalsh(Xr.t() @ Xr)[-1].item())
            beta = (gamma * xop * step.norm(dim=0) * (Xr @ step).norm(dim=0)).norm().item()
            beta_wc = (
                math.sqrt(C) * 4 * gamma * k * k / (lam * lam * n2 * n2) * n2
            )  # Thm 1 batch form, per class, C classes
            true_res = grad(Xr, Yr, Bn, W2).norm().item()
            noremove_res = grad(Xr, Yr, Bn, W).norm().item()
            more = []
            W1 = W2
            for _ in range(
                nsteps - 1
            ):  # further Newton steps: the same Taylor bound applies to each step from its own start
                g = grad(Xr, Yr, Bn, W2)
                S2 = torch.sigmoid(Xr @ W2)
                S2 = S2 * (1 - S2)
                st2 = torch.zeros_like(W)
                for c in range(C):
                    st2[:, c] = torch.linalg.solve(Xr.t() @ (Xr * S2[:, c : c + 1]) + lam * n2 * I, -g[:, c])
                W2 = W2 + st2
                b2 = (gamma * xop * st2.norm(dim=0) * (Xr @ st2).norm(dim=0)).norm().item()
                t2 = grad(Xr, Yr, Bn, W2).norm().item()
                more.append(
                    dict(
                        beta=b2,
                        true_res=t2,
                        eps_bound=cc * b2 / sig,
                        eps_true=cc * t2 / sig,
                        acc=acc(W2, Xt, d.Yt),
                    )
                )
            Wr = fit(Xr, Yr, Bn, W0=W2)
            W2f = W2
            W2 = W1
            res["runs"].append(
                dict(
                    mode=mode,
                    k=k,
                    beta=beta,
                    beta_wc=beta_wc,
                    true_res=true_res,
                    noremove_res=noremove_res,
                    eps_bound=cc * beta / sig,
                    eps_wc=cc * beta_wc / sig,
                    eps_true=cc * true_res / sig,
                    more=more,
                    dist_final=(W2f - Wr).norm().item(),
                    step=step.norm().item(),
                    dist_newton=(W2 - Wr).norm().item(),
                    dist_none=(W - Wr).norm().item(),
                    acc_newton=acc(W2, Xt, d.Yt),
                    acc_retrain=acc(Wr, Xt, d.Yt),
                    forget_newton=acc(W2, Xf, Yi[fi]),
                    forget_before=acc(W, Xf, Yi[fi]),
                )
            )
    return res


def job_langevin(ds, seed, p, d):
    """The paper's mechanism in its best case: noisy full-batch GD on a lam-strongly-convex, L-smooth objective (mean softmax CE
    on unit-norm inputs + lam/2 |W|^2; L <= 1/2 + lam). Each step is a c-contraction, c = (L-lam)/(L+lam) for lr 2/(L+lam).
    Unlearning: start from the trained model w_D, run K noisy GD steps on the retain objective. Certifying algorithm: the same
    from w_D'. Privacy amplification by iteration: D_alpha <= alpha * c^2K Delta^2 (1-c^2) / (2 sig^2 (1-c^2K)), with the
    worst-case Delta = 2kG/(lam n) + optimisation slack (G = sqrt 2). K is the smallest giving rho <= RHO_EPS1 (eps=1).
    Baselines with the same K and noise: noisy GD from zero (exact retraining, eps=0) and noiseless GD from zero.
    """
    lam, s_rel = p[0], p[1]
    ddmode = len(p) > 2
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)
    KMAX = 400 if SMOKE else 60000

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()

    def fit(A, Y):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = obj(A, Y, W)
            l.backward()
            return l

        opt.step(cl)
        W = W.detach()
        Wg = W.clone().requires_grad_(True)
        obj(A, Y, Wg).backward()
        return W, Wg.grad.norm().item()

    acc = lambda W: ((Xt @ W).argmax(1) == d.Yt).float().mean().item()

    def gd(A, Y, W0, K, sig, gseed, log_at=()):
        W = W0.clone().float()
        A = A.float()
        gen = gen_for(gseed)
        out = {}
        for t in range(1, K + 1):
            Pm = torch.softmax(A @ W, 1)
            Pm[torch.arange(len(Y), device=A.device), Y] -= 1
            W = W - lr * (A.t() @ Pm / len(Y) + lam * W)
            if sig > 0:
                W = W + sig * torch.randn(W.shape, device=W.device, generator=gen)
            if t in log_at:
                out[t] = acc(W.double())
        return W.double(), out

    WD, gD = fit(X, Yi)
    res = dict(
        kind="langevin",
        ds=ds,
        seed=seed,
        lam=lam,
        s_rel=s_rel,
        c=c,
        lr=lr,
        dim=dim * C,
        norm=WD.norm().item(),
        acc_D=acc(WD),
        gradnorm_D=gD,
        runs=[],
    )
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    sig = s_abs * math.sqrt(1 - c * c)
    ks = [1, 54] if SMOKE else [1, 54, 540, int(round(0.1 * N))]
    modes = ("rand", "cls") if ddmode else ("rand",)
    for mode, k in [(m, k) for m in modes for k in ks]:
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        if mode == "cls":
            idx0 = (Yi == 0).nonzero().flatten()
            if k > len(idx0):
                continue
            keep[idx0[-k:]] = False
        else:
            keep[N - k :] = False
        Xr, Yr = X[keep], Yi[keep]
        n2 = N - k
        WR, gR = fit(Xr, Yr)
        dtrue = (WD - WR).norm().item()
        dbound = 2 * k * G / (lam * N) + (gD + gR) / lam

        def need(Delta):
            r = 2 * s_abs**2 * RHO_EPS1 / (Delta**2 + 2 * s_abs**2 * RHO_EPS1)
            return max(1, math.ceil(math.log(r) / (2 * math.log(c))))

        K, Ko = need(dbound), need(dtrue)
        if ddmode:
            # provable data-dependent bound: F_R is lam-strongly convex, so |w_D - w*_R| <= |grad F_R(w_D)| / lam;
            # computable from D and Df alone (no retraining)
            Wg = WD.clone().requires_grad_(True)
            obj(Xr, Yr, Wg).backward()
            gRD = Wg.grad.norm().item()
            ddb = (gRD + gR) / lam
            Kd = need(ddb)
            row = dict(
                mode=mode,
                k=k,
                delta_true=dtrue,
                delta_bound=dbound,
                delta_dd=ddb,
                K=K,
                K_oracle=Ko,
                K_dd=Kd,
                s_abs=s_abs,
                sig=sig,
                acc_R=acc(WR),
            )
            Wu, _ = gd(Xr, Yr, WD, Kd, sig, h("lv2", ds, seed, lam, s_rel, mode, k, 0))
            # retraining cost: clean GD from zero, first step within 0.002 / 0.005 of acc_R
            Kmax = min(KMAX, max(K, 4 * Kd, 200))
            step = max(1, Kmax // 400)
            logs = tuple(range(step, Kmax + 1, step))
            _, lc = gd(Xr, Yr, torch.zeros_like(WD), Kmax, 0.0, 0, logs)
            aR = row["acc_R"]
            first = lambda tol: next((t for t in sorted(lc) if lc[t] >= aR - tol), None)
            Wz, _ = gd(Xr, Yr, torch.zeros_like(WD), Kd, sig, h("lv2", ds, seed, lam, s_rel, mode, k, 1))
            row.update(
                acc_unlearn_dd=acc(Wu),
                dist_unlearn_R=(Wu - WR).norm().item(),
                acc_scratch_noisy_Kdd=acc(Wz),
                acc_scratch_clean_Kdd=lc.get(min(lc, key=lambda t: abs(t - Kd))),
                retrain_steps_002=first(0.002),
                retrain_steps_005=first(0.005),
                retrain_Kmax=Kmax,
            )
            res["runs"].append(row)
            continue
        row = dict(
            k=k,
            delta_true=dtrue,
            delta_bound=dbound,
            diam=G / lam,
            K=K,
            K_oracle=Ko,
            s_abs=s_abs,
            sig=sig,
            acc_R=acc(WR),
        )
        if K <= KMAX:
            Kr = K
            logs = tuple(sorted({max(1, Kr // 8), max(1, Kr // 4), max(1, Kr // 2), Kr}))
            Wu, lu = gd(Xr, Yr, WD, Kr, sig, h("lv", ds, seed, lam, s_rel, k, 0), logs)
            W0 = torch.zeros_like(WD)
            Wz, lz = gd(Xr, Yr, W0, Kr, sig, h("lv", ds, seed, lam, s_rel, k, 1), logs)
            Wc, lc = gd(Xr, Yr, W0, Kr, 0.0, 0, logs)
            row.update(
                acc_unlearn=acc(Wu),
                acc_scratch_noisy=acc(Wz),
                acc_scratch_clean=acc(Wc),
                curve_unlearn=lu,
                curve_scratch_noisy=lz,
                curve_scratch_clean=lc,
                dist_unlearn_R=(Wu - WR).norm().item(),
                dist_scratch_R=(Wz - WR).norm().item(),
            )
        res["runs"].append(row)
    return res


def job_cap(ds, seed, p, d):
    """Df-independent version of Finding 24. Fix a cap tau (from a data-independent grid) on the per-sample regularised
    gradient norm q_i = |x_i (p_i - e_yi)^T + lam W_D|. Then |grad F_R(w_D)| <= (k mean_f q + n gD)/(n-k), so with
    mean_f q <= tau, K(tau, k) is fixed before seeing Df. Requests that violate the cap fall back to retraining (+K steps,
    i.e. run the reference itself). Reports eligibility of random / one-class forget sets and expected cost vs retraining.
    """
    lam, s_rel = p[0], p[1]
    vec = len(p) > 2
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()
    W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W],
        lr=1.0,
        max_iter=100 if SMOKE else 3000,
        tolerance_grad=1e-10,
        tolerance_change=1e-15,
        history_size=30,
        line_search_fn="strong_wolfe",
    )

    def cl():
        opt.zero_grad()
        l = obj(X, Yi, W)
        l.backward()
        return l

    opt.step(cl)
    WD = W.detach()
    Wg = WD.clone().requires_grad_(True)
    obj(X, Yi, Wg).backward()
    gD = Wg.grad.norm().item()
    acc = lambda W: ((Xt @ W).argmax(1) == d.Yt).float().mean().item()
    Pm = torch.softmax(X @ WD, 1)
    Pm[torch.arange(N, device=X.device), Yi] -= 1  # p - e_y
    q2 = Pm.pow(2).sum(1) * X.pow(2).sum(1) + 2 * lam * ((X @ WD) * Pm).sum(1) + lam**2 * WD.pow(2).sum()
    q = q2.clamp_min(0).sqrt()
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    sig = s_abs * math.sqrt(1 - c * c)

    def need(Delta):
        r = 2 * s_abs**2 * RHO_EPS1 / (Delta**2 + 2 * s_abs**2 * RHO_EPS1)
        return max(1, math.ceil(math.log(r) / (2 * math.log(c))))

    # retraining cost: clean GD from zero on full data, first step within 0.002 / 0.005 of acc_D
    aD = acc(WD)
    Wc = torch.zeros(dim, C, device=X.device, dtype=torch.float32)
    Xf = X.float()
    r002 = r005 = None
    for t in range(1, (400 if SMOKE else 20000) + 1):
        Pc = torch.softmax(Xf @ Wc, 1)
        Pc[torch.arange(N, device=X.device), Yi] -= 1
        Wc = Wc - lr * (Xf.t() @ Pc / N + lam * Wc)
        if t % 5 == 0:
            a = acc(Wc.double())
            if r005 is None and a >= aD - 0.005:
                r005 = t
            if a >= aD - 0.002:
                r002 = t
                break
    qs = torch.quantile(q.float().cpu(), torch.tensor([0.5, 0.9, 0.99, 0.999, 1.0])).tolist()
    res = dict(
        kind="cap",
        ds=ds,
        seed=seed,
        lam=lam,
        s_rel=s_rel,
        acc_D=aD,
        norm=WD.norm().item(),
        gD=gD,
        c=c,
        q_quant=qs,
        retrain_002=r002,
        retrain_005=r005,
        rows=[],
    )
    taus = (
        [0.0003, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
        if vec
        else [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    ) + [G + lam * WD.norm().item()]
    gen = torch.Generator().manual_seed(h("cap", ds, seed))
    ks = [1, 54] if SMOKE else [1, 10, 54, 540, int(round(0.01 * N)), int(round(0.1 * N))]
    qc = q.cpu()
    Yc = Yi.cpu()
    NS = 50 if SMOKE else 400
    if vec:  # eligibility on |mean_f (g_i + lam W)| (a vector norm: random forget gradients cancel)
        res["kind"] = "capvec"

        def stat(ix):
            ix = ix.to(X.device)
            return ((X[ix].t() @ Pm[ix]) / len(ix) + lam * WD).norm().cpu()

    else:
        stat = lambda ix: qc[ix].mean()
    for k in sorted(set(ks)):
        mr = torch.stack([stat(torch.randperm(N, generator=gen)[:k]) for _ in range(NS)])
        mc = []
        for _ in range(NS):
            cls = int(torch.randint(C, (1,), generator=gen))
            idx = (Yc == cls).nonzero().flatten()
            if k <= len(idx):
                mc.append(stat(idx[torch.randperm(len(idx), generator=gen)[:k]]))
        mc = torch.stack(mc) if mc else None
        for tau in taus:
            Delta = (k * tau + N * gD) / ((N - k) * lam) + gD / lam
            row = dict(
                k=k,
                tau=tau,
                Delta=Delta,
                K=need(Delta),
                elig_rand=(mr <= tau).float().mean().item(),
                elig_cls=(mc <= tau).float().mean().item() if mc is not None else None,
            )
            res["rows"].append(row)
        # worst-case (Finding 23) for reference
        res["rows"].append(
            dict(
                k=k,
                tau="worst",
                Delta=2 * k * G / (lam * N) + 2 * gD / lam,
                K=need(2 * k * G / (lam * N) + 2 * gD / lam),
                elig_rand=1.0,
                elig_cls=1.0,
            )
        )
        # sanity: true |grad F_R(w_D)| <= k mean q + n gD over (n-k) for one random set
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        perm = torch.randperm(N, generator=gen)[:k]
        keep[perm.to(X.device)] = False
        Wg = WD.clone().requires_grad_(True)
        obj(X[keep], Yi[keep], Wg).backward()
        res["rows"].append(
            dict(
                k=k,
                tau="check",
                gradR=Wg.grad.norm().item(),
                bound=(k * qc[perm].mean().item() + N * gD) / (N - k),
            )
        )
    return res


def job_proof(ds, seed, p, d):
    """Numerical checks of PROOFS.md. (T3) exact identity grad F_R(w_D) = (n grad F_D(w_D) - k mean_f v)/(n-k), v_i = g_i + lam W.
    (T4) E|mean_f v|^2 for a uniformly random forget set = |vbar|^2 + (n-k)/(k(n-1)) (m2 - |vbar|^2); same within one class.
    (T2/T6) |w_D - w_R| <= |grad F_R(w_D)|/lam, and contraction: |GD^t(w_D) - GD^t(w_R)| <= c^t |w_D - w_R|; how tight?
    Local-quadratic interval for the number of steps really needed (same-covariance Gaussians): K_lo <= K_quad <= K_hi.
    """
    lam, s_rel = p
    F64 = torch.float64
    C = d.ncls

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()

    def fit(A, Y):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = obj(A, Y, W)
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    def grad(A, Y, W):
        Pm = torch.softmax(A @ W, 1)
        Pm[torch.arange(len(Y), device=A.device), Y] -= 1
        return A.t() @ Pm / len(Y) + lam * W

    WD = fit(X, Yi)
    gDv = grad(X, Yi, WD)
    gD = gDv.norm().item()
    Pm = torch.softmax(X @ WD, 1)
    Pm[torch.arange(N, device=X.device), Yi] -= 1
    q2 = (
        Pm.pow(2).sum(1) * X.pow(2).sum(1) + 2 * lam * ((X @ WD) * Pm).sum(1) + lam**2 * WD.pow(2).sum()
    ).clamp_min(0)
    m2 = q2.mean().item()
    vmean = lambda ix: (X[ix].t() @ Pm[ix]) / len(ix) + lam * WD
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    res = dict(
        kind="proof",
        ds=ds,
        seed=seed,
        lam=lam,
        s_rel=s_rel,
        c=c,
        norm=WD.norm().item(),
        gD=gD,
        m2=m2,
        vbar=vmean(torch.arange(N, device=X.device)).norm().item(),
        rows=[],
    )
    gen = torch.Generator().manual_seed(h("proof", ds, seed))
    Yc = Yi.cpu()
    NS = 30 if SMOKE else 1000
    cls0 = (Yc == 0).nonzero().flatten()
    n0 = len(cls0)
    mu0 = vmean(cls0.to(X.device)).norm().item()
    m20 = q2[cls0.to(X.device)].mean().item()
    res.update(n_cls0=n0, mu_cls0=mu0, m2_cls0=m20)
    ks = [1, 54] if SMOKE else [1, 10, 54, 540, int(round(0.1 * N))]
    for k in ks:
        er = (
            sum(
                vmean(torch.randperm(N, generator=gen)[:k].to(X.device)).pow(2).sum().item()
                for _ in range(NS)
            )
            / NS
        )
        pr = res["vbar"] ** 2 + (N - k) / (k * (N - 1)) * (m2 - res["vbar"] ** 2)
        row = dict(k=k, Ev2_rand=er, pred_rand=pr)
        if k <= n0:
            ec = (
                sum(
                    vmean(cls0[torch.randperm(n0, generator=gen)[:k]].to(X.device)).pow(2).sum().item()
                    for _ in range(NS)
                )
                / NS
            )
            row.update(Ev2_cls=ec, pred_cls=mu0**2 + (n0 - k) / (k * max(n0 - 1, 1)) * (m20 - mu0**2))
        for mode in ("rand", "cls"):
            if mode == "cls" and k > n0:
                continue
            ix = (
                torch.randperm(N, generator=gen)[:k]
                if mode == "rand"
                else cls0[torch.randperm(n0, generator=gen)[:k]]
            )
            keep = torch.ones(N, dtype=torch.bool, device=X.device)
            keep[ix.to(X.device)] = False
            Xr, Yr = X[keep], Yi[keep]
            gR = grad(Xr, Yr, WD)
            ident = (gR - (N * gDv - k * vmean(ix.to(X.device))) / (N - k)).norm().item()
            WR = fit(Xr, Yr)
            gRR = grad(Xr, Yr, WR).norm().item()
            dtrue = (WD - WR).norm().item()
            ddb = gR.norm().item() / lam
            thr = 2 * s_abs**2 * RHO_EPS1  # need c^2K D^2 (1-c^2)/(1-c^2K) <= thr (1-c^2)  [PABI]

            def need(Delta):
                r = thr / (Delta**2 + thr)
                return max(1, math.ceil(math.log(r) / (2 * math.log(c))))

            Ko = need(dtrue)
            Kd = need(ddb)
            A, B = WD.clone(), WR.clone()
            K_lo = K_hi = None
            worst = 0.0
            curve = {}
            T = max(Ko, 50)
            for t in range(1, T + 1):
                A = A - lr * grad(Xr, Yr, A)
                B = B - lr * grad(Xr, Yr, B)
                u = (A - B).norm().item()
                worst = max(worst, u / (c**t * dtrue))
                if K_lo is None and u * u * (1 - c * c) / (1 - c ** (2 * t)) <= thr * (1 - c * c):
                    K_lo = t
                if K_hi is None and u * u <= thr * (1 - c * c):
                    K_hi = t
                if t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000):
                    curve[t] = u / dtrue
            row[mode] = dict(
                ident_err=ident,
                gradR=gR.norm().item(),
                delta_true=dtrue,
                delta_dd=ddb,
                gRR=gRR,
                sc_ratio=dtrue / ddb,
                K_oracle=Ko,
                K_dd=Kd,
                K_lo=K_lo,
                K_hi=K_hi,
                T=T,
                contraction_worst=worst,
                curve=curve,
            )
        res["rows"].append(row)
    return res


def job_sgd(ds, seed, p, d):
    """Theorem 7 (PROOFS.md): with minibatches drawn independently of the iterate, every step is still a c-contraction, so the
    certified K does not depend on the batch size b. Cost in gradient evaluations = K*b. Compare with SGD retraining from zero at
    the same b and step size: steps to reach the accuracy the unlearned model ends with."""
    lam, s_rel = p
    F64 = torch.float64
    C = d.ncls

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt).float()
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()
    W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W],
        lr=1.0,
        max_iter=100 if SMOKE else 3000,
        tolerance_grad=1e-10,
        tolerance_change=1e-15,
        history_size=30,
        line_search_fn="strong_wolfe",
    )

    def cl():
        opt.zero_grad()
        l = obj(X, Yi, W)
        l.backward()
        return l

    opt.step(cl)
    WD = W.detach()

    def grad(A, Y, Wm):
        Pm = torch.softmax(A @ Wm, 1)
        Pm[torch.arange(len(Y), device=A.device), Y] -= 1
        return A.t() @ Pm / len(Y) + lam * Wm

    gD = grad(X, Yi, WD).norm().item()
    acc = lambda Wm: ((Xt @ Wm.float()).argmax(1) == d.Yt).float().mean().item()
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    sig = s_abs * math.sqrt(1 - c * c)
    thr = 2 * s_abs**2 * RHO_EPS1
    need = lambda Delta: max(1, math.ceil(math.log(thr / (Delta**2 + thr)) / (2 * math.log(c))))
    res = dict(
        kind="sgd",
        ds=ds,
        seed=seed,
        lam=lam,
        s_rel=s_rel,
        c=c,
        acc_D=acc(WD),
        norm=WD.norm().item(),
        gD=gD,
        rows=[],
    )
    Xf = X.float()
    gen = gen_for(h("sgd", ds, seed, lam, s_rel))
    ks = [54] if SMOKE else [1, 54, 540, int(round(0.1 * N))]
    bs = [0, 256] if SMOKE else [0, 4096, 512, 64, 8]
    for k in ks:
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[N - k :] = False
        Xr, Yr = Xf[keep], Yi[keep]
        n2 = N - k
        ddb = (grad(X[keep], Yr, WD).norm().item() + 2 * gD) / lam
        Kd = need(ddb)
        Kw = need(2 * k * math.sqrt(2.0) / (lam * N) + 2 * gD / lam)
        for b in bs:

            def step(Wm, noisy):
                if b == 0:
                    A, Y = Xr, Yr
                else:
                    ix = torch.randint(n2, (b,), device=Xr.device, generator=gen)
                    A, Y = Xr[ix], Yr[ix]
                Wm = Wm - lr * grad(A, Y, Wm)
                return Wm + sig * torch.randn(Wm.shape, device=Wm.device, generator=gen) if noisy else Wm

            row = dict(k=k, b=b or n2, K_dd=Kd, K_worst=Kw, delta_dd=ddb)
            for name, KK in (("dd", Kd), ("worst", Kw)):
                Wu = WD.float().clone()
                tail = []
                for t in range(1, KK + 1):
                    Wu = step(Wu, True)
                    if t > KK - 5:
                        tail.append(acc(Wu))
                row["acc_unl_" + name] = sum(tail) / len(tail)
            # SGD retraining from zero, same b and step size, no noise: first step whose running mean of 3 evals reaches target
            tgt = row["acc_unl_dd"]
            Wc = torch.zeros_like(WD).float()
            hist = []
            hit = {}
            Tmax = 300 if SMOKE else max(4 * Kw, 3000)
            ev = max(1, Tmax // 1500)
            for t in range(1, Tmax + 1):
                Wc = step(Wc, False)
                if t % ev == 0:
                    hist.append(acc(Wc))
                    a3 = sum(hist[-3:]) / len(hist[-3:])
                    for nm, tg in (
                        ("unl", tgt - 0.002),
                        ("d005", res["acc_D"] - 0.005),
                        ("d002", res["acc_D"] - 0.002),
                    ):
                        if nm not in hit and len(hist) >= 3 and a3 >= tg:
                            hit[nm] = t
                    if len(hit) == 3:
                        break
            row.update(
                retrain_to_unl=hit.get("unl"),
                retrain_005=hit.get("d005"),
                retrain_002=hit.get("d002"),
                retrain_Tmax=Tmax,
                retrain_best=max(hist),
            )
            res["rows"].append(row)
    return res


def job_lvaudit(ds, seed, p, d):
    """Monte-Carlo audit of Theorem 1 on real data (subset of n0 samples so that thousands of runs are affordable).
    R noisy-GD runs from w_D and R from w_R (true retrained model); at checkpoints K the outputs are projected on the unit
    vector along the noiseless gap u_K = T^K(w_D) - T^K(w_R). mu_hat = (mean_D - mean_R)/pooled std is the measured
    distinguishability along that direction; rho_hat = mu_hat^2/2 is a lower bound on the true Renyi rate (data processing)
    and is compared with the Theorem-1 bound computed from the true Delta."""
    lam, s_rel, k = p
    F64 = torch.float64
    C = d.ncls
    n0 = 2000 if SMOKE else 6000
    R = 200 if SMOKE else 2000
    CH = 100

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))[:n0]
    Yi = d.ypool[:n0]
    N, dim = X.shape
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()

    def fit(A, Y):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-11,
            tolerance_change=1e-16,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = obj(A, Y, W)
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    WD = fit(X, Yi)
    Xr, Yr = X[: N - k], Yi[: N - k]
    WR = fit(Xr, Yr)
    n2 = N - k
    dtrue = (WD - WR).norm().item()
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    sig = s_abs * math.sqrt(1 - c * c)
    thr = 2 * s_abs**2 * RHO_EPS1
    Ko = max(1, math.ceil(math.log(thr / (dtrue**2 + thr)) / (2 * math.log(c))))
    Ks = sorted({max(1, Ko // 4), max(1, Ko // 2), max(1, (3 * Ko) // 4), Ko})
    Ks = [K for K in Ks if K <= (40 if SMOKE else 500)]
    res = dict(
        kind="lvaudit",
        ds=ds,
        seed=seed,
        lam=lam,
        s_rel=s_rel,
        k=k,
        n0=N,
        c=c,
        norm=WD.norm().item(),
        delta_true=dtrue,
        s_abs=s_abs,
        K_oracle=Ko,
        R=R,
        rows=[],
    )
    if not Ks:
        return res
    oh = torch.zeros(n2, C, device=X.device, dtype=F64)
    oh[torch.arange(n2, device=X.device), Yr] = 1

    def stepb(Wb):  # Wb: (r, dim, C)
        Pm = torch.softmax(Xr @ Wb, -1) - oh
        return Wb - lr * (Xr.t() @ Pm / n2 + lam * Wb)

    # noiseless gap directions
    A, B = WD[None].clone(), WR[None].clone()
    U = {}
    for t in range(1, Ks[-1] + 1):
        A, B = stepb(A), stepb(B)
        if t in Ks:
            U[t] = ((A - B)[0], (A + B)[0] / 2)
    gen = gen_for(h("lvaudit", ds, seed, lam, s_rel, k))
    proj = {K: ([], []) for K in Ks}
    for side, W0 in ((0, WD), (1, WR)):
        for _ in range(R // CH):
            Wb = W0[None].repeat(CH, 1, 1)
            for t in range(1, Ks[-1] + 1):
                Wb = stepb(Wb) + sig * torch.randn(Wb.shape, device=Wb.device, dtype=F64, generator=gen)
                if t in Ks:
                    u, mid = U[t]
                    proj[t][side].append((((Wb - mid) * (u / u.norm())).sum((1, 2))).cpu())
    for K in Ks:
        a, b = torch.cat(proj[K][0]), torch.cat(proj[K][1])
        u = U[K][0].norm().item()
        sd = math.sqrt((a.var().item() + b.var().item()) / 2)
        mu = (a.mean() - b.mean()).item() / sd
        S = (1 - c ** (2 * K)) / (1 - c * c)
        res["rows"].append(
            dict(
                K=K,
                u_norm=u,
                u_pred_c=c**K * dtrue,
                mean_gap=(a.mean() - b.mean()).item(),
                sd=sd,
                sd_max=sig * math.sqrt(S),
                mu_hat=mu,
                mu_se=math.sqrt(2.0 / len(a)),
                rho_hat=mu * mu / 2,
                rho_bound=c ** (2 * K) * dtrue**2 / (2 * sig**2 * S),
                skew=(((a - a.mean()) / a.std()) ** 3).mean().item(),
                kurt=(((a - a.mean()) / a.std()) ** 4).mean().item(),
            )
        )
    return res


def job_adv(ds, seed, p, d):
    """Adversarial forget sets: choose the k samples whose regularised gradients v_i = g_i + lam W are most aligned
    (alternating maximisation of |sum_S v_i|: pick top-k by <v_i,u>, set u = normalised sum; several starts).
    Compares |mean_S v| with random sets (Thm 3), one-class sets and the worst-case constant G + lam|W| <= 2 sqrt 2, and checks
    the certificate chain on the adversarial set (true Delta vs data-dependent bound vs worst case)."""
    lam, s_rel = p
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    L = 0.5 + lam
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()

    def fit(A, Y):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = obj(A, Y, W)
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    WD = fit(X, Yi)
    Rm = torch.softmax(X @ WD, 1)
    Rm[torch.arange(N, device=X.device), Yi] -= 1
    vsum = lambda ix: X[ix].t() @ Rm[ix] + len(ix) * lam * WD
    score = lambda U: ((X @ U) * Rm).sum(1) + lam * (WD * U).sum()
    q = (Rm.pow(2).sum(1) + 2 * lam * ((X @ WD) * Rm).sum(1) + lam**2 * WD.pow(2).sum()).clamp_min(0).sqrt()
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    thr = 2 * s_abs**2 * RHO_EPS1
    need = lambda Delta: max(1, math.ceil(math.log(thr / (Delta**2 + thr)) / (2 * math.log(c))))
    res = dict(
        kind="adv",
        ds=ds,
        seed=seed,
        lam=lam,
        s_rel=s_rel,
        c=c,
        norm=WD.norm().item(),
        m2=q.pow(2).mean().item(),
        qmax=q.max().item(),
        worst_const=G + lam * WD.norm().item(),
        rows=[],
    )
    gen = torch.Generator().manual_seed(h("adv", ds, seed))
    starts = [vsum((Yi == cc).nonzero().flatten()) for cc in range(min(C, 10))]
    starts += [vsum(torch.randperm(N, generator=gen)[:50].to(X.device)) for _ in range(3)] + [
        vsum(q.topk(50).indices)
    ]
    for k in ([1, 54] if SMOKE else [1, 10, 54, 540, int(round(0.1 * N))]):
        best, bix = -1.0, None
        for U in starts:
            U = U / U.norm()
            last = -1.0
            for _ in range(30):
                ix = score(U).topk(k).indices
                V = vsum(ix)
                val = V.norm().item() / k
                if val <= last + 1e-12:
                    break
                last = val
                U = V / V.norm()
            if last > best:
                best, bix = last, ix
        rnd = math.sqrt((N - k) / (k * (N - 1)) * res["m2"])
        cls0 = (Yi == 0).nonzero().flatten()
        row = dict(
            k=k,
            adv=best,
            rand_rms=rnd,
            cls0=(vsum(cls0[:k]).norm().item() / k) if k <= len(cls0) else None,
            topq=vsum(q.topk(k).indices).norm().item() / k,
            n_classes_in_adv=len(torch.unique(Yi[bix])),
        )
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[bix] = False
        WR = fit(X[keep], Yi[keep])
        dtrue = (WD - WR).norm().item()
        ddb = k * best / ((N - k) * lam)
        wc = 2 * k * G / (lam * N)
        row.update(
            delta_true=dtrue,
            delta_dd=ddb,
            delta_worst=wc,
            K_oracle=need(dtrue),
            K_dd=need(ddb),
            K_worst=need(wc),
        )
        # Theorem 8 on the adversarial set: truncated CG (15 its) with certified residual correction, 3 fixed-point rounds
        Xr = X[keep]
        n2 = N - k
        Pr = torch.softmax(Xr @ WD, 1)
        Rr = Pr.clone()
        Rr[torch.arange(n2, device=X.device), Yi[keep]] -= 1
        g = Xr.t() @ Rr / n2 + lam * WD
        gn = g.norm().item()
        rb = gn / lam
        its = 0
        for _ in range(3):
            phi = (1 - math.exp(-G * rb)) / (G * rb)
            x = torch.zeros_like(g)
            r = g.clone()
            pdir = r.clone()
            rs = (r * r).sum()
            for it in range(15):
                Z = Xr @ pdir
                Ap = lam * pdir + phi * (Xr.t() @ (Pr * Z - Pr * (Pr * Z).sum(1, keepdim=True)) / n2)
                a = rs / (pdir * Ap).sum()
                x = x + a * pdir
                r = r - a * Ap
                rs2 = (r * r).sum()
                its += 1
                pdir = r + (rs2 / rs) * pdir
                rs = rs2
            new = math.sqrt(max((g * x).sum().item() + rs.item() / lam, 0.0) / lam)
            if new >= rb * (1 - 1e-3):
                break
            rb = new
        row.update(delta_dd_exact=gn / lam, delta_sc=rb, K_sc=need(rb), sc_its=its)
        res["rows"].append(row)
    return res


def job_sc(ds, seed, p, d):
    """Theorem 8 (PROOFS.md): curvature-aware sensitivity bound. With g = grad F_R(w_D), r0 = |g|/lam,
    phi(r) = (1 - exp(-sqrt2 r))/(sqrt2 r) and M0 = lam I + phi(r0) H_data,R(w_D):  |w_D - w_R*|^2 <= g^T M0^{-1} g / lam.
    Iterated (r1 = new bound -> phi(r1) ...) until it stops improving. CG with Hessian-vector products."""
    lam, s_rel = p
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    L = 0.5 + lam
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()

    def fit(A, Y):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = obj(A, Y, W)
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    WD = fit(X, Yi)
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    thr = 2 * s_abs**2 * RHO_EPS1
    need = lambda Delta: max(1, math.ceil(math.log(thr / (Delta**2 + thr)) / (2 * math.log(c))))
    res = dict(kind="sc", ds=ds, seed=seed, lam=lam, s_rel=s_rel, c=c, norm=WD.norm().item(), rows=[])
    gen = torch.Generator().manual_seed(h("sc", ds, seed))
    cls0 = (Yi == 0).nonzero().flatten().cpu()
    for mode in ("rand", "cls"):
        for k in ([1, 54] if SMOKE else [1, 10, 54, 540, int(round(0.1 * N))]):
            if mode == "cls" and k > len(cls0):
                continue
            ix = (
                torch.randperm(N, generator=gen)[:k]
                if mode == "rand"
                else cls0[torch.randperm(len(cls0), generator=gen)[:k]]
            )
            keep = torch.ones(N, dtype=torch.bool, device=X.device)
            keep[ix.to(X.device)] = False
            Xr, Yr = X[keep], Yi[keep]
            n2 = N - k
            Pr = torch.softmax(Xr @ WD, 1)
            Rm = Pr.clone()
            Rm[torch.arange(n2, device=X.device), Yr] -= 1
            g = Xr.t() @ Rm / n2 + lam * WD
            gn = g.norm().item()
            r0 = gn / lam

            def hvp(V):
                Z = Xr @ V
                return Xr.t() @ (Pr * Z - Pr * (Pr * Z).sum(1, keepdim=True)) / n2

            def quad(phi):  # g^T (lam I + phi H)^{-1} g by CG
                x = torch.zeros_like(g)
                r = g.clone()
                pdir = r.clone()
                rs = (r * r).sum()
                for it in range(3000):
                    Ap = lam * pdir + phi * hvp(pdir)
                    a = rs / (pdir * Ap).sum()
                    x = x + a * pdir
                    r = r - a * Ap
                    rs2 = (r * r).sum()
                    if rs2.sqrt().item() < 1e-11 * gn:
                        break
                    pdir = r + (rs2 / rs) * pdir
                    rs = rs2
                return (g * x).sum().item(), it + 1

            phi_of = lambda r: (1 - math.exp(-G * r)) / (G * r) if r > 1e-12 else 1.0
            rb = r0
            hist = [r0]
            its = 0
            for _ in range(8):
                qv, it = quad(phi_of(rb))
                its += it
                new = math.sqrt(max(qv, 0.0) / lam)
                if new >= rb * (1 - 1e-4):
                    break
                rb = new
                hist.append(rb)
            q1, _ = quad(1.0)  # no self-concordance discount (not a certificate): local-quadratic value
            WR = fit(Xr, Yr)
            dtrue = (WD - WR).norm().item()
            res["rows"].append(
                dict(
                    mode=mode,
                    k=k,
                    delta_true=dtrue,
                    delta_dd=r0,
                    delta_sc=rb,
                    delta_quad=math.sqrt(max(q1, 0) / lam),
                    delta_worst=2 * k * G / (lam * N),
                    hist=hist,
                    cg_its=its,
                    phi0=phi_of(r0),
                    phi_final=phi_of(rb),
                    K_oracle=need(dtrue),
                    K_dd=need(r0),
                    K_sc=need(rb),
                    K_worst=need(2 * k * G / (lam * N)),
                )
            )
    return res


def job_scdist(ds, seed, p, d):
    """Distribution of the Theorem-8 bound over random forget sets (for the fixed-K protocol of Theorem 5 with the cap placed
    on Delta_sc itself): NS random sets per k, records Delta_sc and Delta_dd for each. No retraining."""
    lam, NS = p
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()
    W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W],
        lr=1.0,
        max_iter=100 if SMOKE else 3000,
        tolerance_grad=1e-10,
        tolerance_change=1e-15,
        history_size=30,
        line_search_fn="strong_wolfe",
    )

    def cl():
        opt.zero_grad()
        l = obj(X, Yi, W)
        l.backward()
        return l

    opt.step(cl)
    WD = W.detach()
    PD = torch.softmax(X @ WD, 1)
    RD = PD.clone()
    RD[torch.arange(N, device=X.device), Yi] -= 1
    res = dict(kind="scdist", ds=ds, seed=seed, lam=lam, norm=WD.norm().item(), dim=dim * C, n=N, rows=[])
    gen = torch.Generator().manual_seed(h("scdist", ds, seed))
    phi_of = lambda r: (1 - math.exp(-G * r)) / (G * r) if r > 1e-12 else 1.0
    for k in ([54] if SMOKE else [10, 54, 540, int(round(0.1 * N))]):
        dd, sc = [], []
        for _ in range(3 if SMOKE else NS):
            keep = torch.ones(N, dtype=torch.bool, device=X.device)
            keep[torch.randperm(N, generator=gen)[:k].to(X.device)] = False
            Xr, Pr = X[keep], PD[keep]
            n2 = N - k
            g = Xr.t() @ RD[keep] / n2 + lam * WD
            gn = g.norm().item()
            rb = gn / lam

            def quad(phi):
                x = torch.zeros_like(g)
                r = g.clone()
                pdir = r.clone()
                rs = (r * r).sum()
                for it in range(2000):
                    Z = Xr @ pdir
                    Ap = lam * pdir + phi * (Xr.t() @ (Pr * Z - Pr * (Pr * Z).sum(1, keepdim=True)) / n2)
                    a = rs / (pdir * Ap).sum()
                    x = x + a * pdir
                    r = r - a * Ap
                    rs2 = (r * r).sum()
                    if rs2.sqrt().item() < 1e-8 * gn:
                        break
                    pdir = r + (rs2 / rs) * pdir
                    rs = rs2
                return (g * x).sum().item()

            dd.append(rb)
            for _ in range(3):
                new = math.sqrt(max(quad(phi_of(rb)), 0.0) / lam) * (1 + 1e-6)
                if new >= rb * (1 - 1e-3):
                    break
                rb = new
            sc.append(rb)
        res["rows"].append(dict(k=k, delta_dd=dd, delta_sc=sc))
    return res


def job_sc2(ds, seed, p, d):
    """Cheap certified versions of Theorem 8: Hessian on a random subsample S of the retain set (H_S <= H_0, still valid) and a
    truncated CG solve with the certified correction  g^T M^{-1} g <= g^T x_j + |r_j|^2 / lam.  One solve at phi(r0).
    Cost in full passes = CG iterations * |S|/n. Random forget sets; truth by retraining."""
    lam, s_rel = p
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    L = 0.5 + lam
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()

    def fit(A, Y):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = obj(A, Y, W)
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    WD = fit(X, Yi)
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    thr = 2 * s_abs**2 * RHO_EPS1
    need = lambda Delta: max(1, math.ceil(math.log(thr / (Delta**2 + thr)) / (2 * math.log(c))))
    res = dict(kind="sc2", ds=ds, seed=seed, lam=lam, s_rel=s_rel, c=c, norm=WD.norm().item(), rows=[])
    gen = torch.Generator().manual_seed(h("sc2", ds, seed))
    phi_of = lambda r: (1 - math.exp(-G * r)) / (G * r) if r > 1e-12 else 1.0
    for k in ([54] if SMOKE else [10, 54, 540, int(round(0.1 * N))]):
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[torch.randperm(N, generator=gen)[:k].to(X.device)] = False
        Xr, Yr = X[keep], Yi[keep]
        n2 = N - k
        Pr = torch.softmax(Xr @ WD, 1)
        Rm = Pr.clone()
        Rm[torch.arange(n2, device=X.device), Yr] -= 1
        g = Xr.t() @ Rm / n2 + lam * WD
        gn = g.norm().item()
        r0 = gn / lam
        phi = phi_of(r0)
        WR = fit(Xr, Yr)
        dtrue = (WD - WR).norm().item()
        row = dict(k=k, delta_true=dtrue, delta_dd=r0, K_oracle=need(dtrue), K_dd=need(r0), variants=[])
        for frac in (1.0, 0.1, 0.02, 0.005):
            m = max(1, int(round(frac * n2)))
            sub = torch.randperm(n2, generator=gen)[:m].to(X.device)
            Xs, Ps = Xr[sub], Pr[sub]
            x = torch.zeros_like(g)
            r = g.clone()
            pdir = r.clone()
            rs = (r * r).sum()
            marks = {}
            for it in range(1, 401):
                Z = Xs @ pdir
                Ap = lam * pdir + phi * (Xs.t() @ (Ps * Z - Ps * (Ps * Z).sum(1, keepdim=True)) / n2)
                a = rs / (pdir * Ap).sum()
                x = x + a * pdir
                r = r - a * Ap
                rs2 = (r * r).sum()
                if it in (2, 5, 10, 20, 40, 80, 400) or rs2.sqrt().item() < 1e-11 * gn:
                    b = math.sqrt(
                        max((g * x).sum().item() + rs2.item() / lam, 0.0) / lam
                    )  # certified for any truncation
                    marks[it] = min(b, r0)
                    if rs2.sqrt().item() < 1e-11 * gn:
                        break
                pdir = r + (rs2 / rs) * pdir
                rs = rs2
            row["variants"].append(dict(frac=frac, marks=marks, K={t: need(b) for t, b in marks.items()}))
        res["rows"].append(row)
    return res


def job_sgd2(ds, seed, p, d):
    """Step-size / batch-size trade-off (Remark after Theorem 7): gamma = gamma0/m gives contraction 1 - gamma*lam, so K grows ~m,
    while minibatch noise shrinks. For each (m, b): certified K (data-dependent bound), accuracy after K noisy SGD steps,
    cost in epochs K*b/n, and SGD retraining from zero with the same (gamma, b): steps to reach the unlearned accuracy - 0.002.
    """
    lam, s_rel = p
    F64 = torch.float64
    C = d.ncls

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt).float()
    L = 0.5 + lam
    g0 = 2.0 / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()
    W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W],
        lr=1.0,
        max_iter=100 if SMOKE else 3000,
        tolerance_grad=1e-10,
        tolerance_change=1e-15,
        history_size=30,
        line_search_fn="strong_wolfe",
    )

    def cl():
        opt.zero_grad()
        l = obj(X, Yi, W)
        l.backward()
        return l

    opt.step(cl)
    WD = W.detach()

    def grad(A, Y, Wm):
        Pm = torch.softmax(A @ Wm, 1)
        Pm[torch.arange(len(Y), device=A.device), Y] -= 1
        return A.t() @ Pm / len(Y) + lam * Wm

    gD = grad(X, Yi, WD).norm().item()
    acc = lambda Wm: ((Xt @ Wm.float()).argmax(1) == d.Yt).float().mean().item()
    s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
    thr = 2 * s_abs**2 * RHO_EPS1
    res = dict(
        kind="sgd2", ds=ds, seed=seed, lam=lam, s_rel=s_rel, acc_D=acc(WD), norm=WD.norm().item(), rows=[]
    )
    Xf = X.float()
    gen = gen_for(h("sgd2", ds, seed, lam, s_rel))
    for k in ([54] if SMOKE else [540, int(round(0.1 * N))]):
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[N - k :] = False
        Xr, Yr = Xf[keep], Yi[keep]
        n2 = N - k
        ddb = (grad(X[keep], Yr, WD).norm().item() + 2 * gD) / lam
        for m in ([1, 4] if SMOKE else [1, 4, 16, 64]):
            gam = g0 / m
            c = (L - lam) / (L + lam) if m == 1 else 1 - gam * lam
            sig = s_abs * math.sqrt(1 - c * c)
            K = max(1, math.ceil(math.log(thr / (ddb**2 + thr)) / (2 * math.log(c))))
            for b in ([256] if SMOKE else [4096, 512, 64, 8]):
                if K * b > 4.0e8:
                    continue  # cap the work per cell

                def step(Wm, noisy):
                    ix = torch.randint(n2, (b,), device=Xr.device, generator=gen)
                    Wm = Wm - gam * grad(Xr[ix], Yr[ix], Wm)
                    return Wm + sig * torch.randn(Wm.shape, device=Wm.device, generator=gen) if noisy else Wm

                Wu = WD.float().clone()
                tail = []
                for t in range(1, K + 1):
                    Wu = step(Wu, True)
                    if t > K - 5:
                        tail.append(acc(Wu))
                au = sum(tail) / len(tail)
                Wc = torch.zeros_like(WD).float()
                hist = []
                hit = None
                Tmax = min(4 * K, int(4.0e8 // b))
                ev = max(1, Tmax // 800)
                for t in range(1, Tmax + 1):
                    Wc = step(Wc, False)
                    if t % ev == 0:
                        hist.append(acc(Wc))
                        if len(hist) >= 3 and sum(hist[-3:]) / 3 >= au - 0.002:
                            hit = t
                            break
                res["rows"].append(
                    dict(
                        k=k,
                        m=m,
                        b=b,
                        K=K,
                        epochs=K * b / n2,
                        acc_unl=au,
                        retrain_steps=hit,
                        retrain_epochs=(hit * b / n2) if hit else None,
                        retrain_best=max(hist),
                        retrain_Tmax=Tmax,
                    )
                )
    return res


def job_op(ds, seed, p, d):
    """Objective-perturbation certificate (Guo et al. 2020, Thm 3) with an arbitrary optimiser for the removal step.
    Train on  mean_S CE + lam/2 |W|^2 + <b,W>/|S|,  b ~ N(0, sigma^2 I)  (sum-loss form: sum CE + lam n/2 |W|^2 + <b,W>).
    Removal = any procedure that returns W with  |grad of the sum-loss on D_R| <= sigma*eps/c, c = sqrt(2 ln(1.5/delta)).
    Counts full passes (gradients + Hessian-vector products) to reach eps=1 from w_D with GD, L-BFGS, Newton-CG, and the same
    optimisers from zero (retraining with the same stopping rule)."""
    lam, sigma = p[0], p[1]
    tscale = p[2] if len(p) > 2 else 1.0
    F64 = torch.float64
    C = d.ncls
    cdel = math.sqrt(2 * math.log(1.5 / 1e-5))

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    gen = torch.Generator().manual_seed(h("op", ds, seed, sigma))
    bvec = (sigma * torch.randn(dim, C, generator=gen, dtype=F64)).to(X.device)
    fresh = (
        len(p) > 3 and p[3] == "fresh"
    )  # Theorem 10: no objective perturbation; stop at |grad| <= lam*s*mu, add N(0, s^2) to the output.
    if fresh:  # sigma is then the relative noise level; s uses a PUBLIC constant in place of |w_D|
        W0c_ = {
            "mnist_lin": {1e-3: 25.0, 1e-2: 8.0},
            "tl_c10_lin": {1e-3: 27.0, 1e-2: 6.0},
            "tl_c100_lin": {1e-3: 26.0, 1e-2: 3.0},
        }[ds][lam]
        bvec = 0 * bvec
        s_out = sigma * W0c_ / math.sqrt(dim * C)
    acc = lambda W: ((Xt @ W).argmax(1) == d.Yt).float().mean().item()
    fixreg = (
        len(p) > 3 and p[3] == "fix"
    )  # keep the sum regulariser lam*N fixed after deletions (not rescaled to lam*n_R)

    def mk(A, Y, b, lamr=None):
        n = len(Y)
        lamr = lam if lamr is None else lamr

        def grad(W):
            Pm = torch.softmax(A @ W, 1)
            Pm[torch.arange(n, device=A.device), Y] -= 1
            return A.t() @ Pm / n + lamr * W + b / n

        def loss(W):
            return F.cross_entropy(A @ W, Y) + lamr / 2 * W.pow(2).sum() + (b * W).sum() / n

        def hvp(W):
            Pr = torch.softmax(A @ W, 1)

            def f(V):
                Z = A @ V
                return A.t() @ (Pr * Z - Pr * (Pr * Z).sum(1, keepdim=True)) / n + lamr * V

            return f

        return grad, loss, hvp

    def run_gd(grad, W0, tau, cap):
        W = W0.clone()
        for t in range(cap + 1):
            g = grad(W)
            if g.norm().item() <= tau:
                return W, t + 1, True
            W = W - lr * g
        return W, cap + 1, False

    def run_lbfgs(grad, loss, W0, tau, cap):
        W = W0.clone().requires_grad_(True)
        calls = [0]
        # chunks of 4 L-BFGS iterations (single-iteration calls stall in torch's implementation); every closure call and every
        # stopping check is counted as one pass
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=4,
            history_size=30,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-14,
            tolerance_change=1e-18,
        )

        def cl():
            opt.zero_grad()
            l = loss(W)
            l.backward()
            calls[0] += 1
            return l

        if grad(W.detach()).norm().item() <= tau:
            return W.detach(), 1, True
        calls[0] += 1
        while calls[0] < cap:
            before = calls[0]
            opt.step(cl)
            if grad(W.detach()).norm().item() <= tau:
                return W.detach(), calls[0] + 1, True
            calls[0] += 1  # the check itself is a pass
            if calls[0] == before + 1:
                break  # optimiser made no closure call: converged to its own tolerance
        return W.detach(), calls[0], False

    def run_newton(grad, hvp, W0, tau, cap):
        W = W0.clone()
        passes = 0
        while passes < cap:
            g = grad(W)
            passes += 1
            gn = g.norm().item()
            if gn <= tau:
                return W, passes, True
            Hf = hvp(W)
            passes += 1  # forming softmax probabilities
            x = torch.zeros_like(g)
            r = -g.clone()
            pd = r.clone()
            rs = (r * r).sum()
            for it in range(200):
                Ap = Hf(pd)
                passes += 1
                a = rs / (pd * Ap).sum()
                x = x + a * pd
                r = r - a * Ap
                rs2 = (r * r).sum()
                if rs2.sqrt().item() <= max(0.5 * tau, 0.1 * gn * min(1.0, math.sqrt(gn))):
                    break
                pd = r + (rs2 / rs) * pd
                rs = rs2
            W = W + x
        return W, passes, False

    def fitfull(lossf):
        W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 4000,
            tolerance_grad=1e-11,
            tolerance_change=1e-16,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = lossf(W)
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    gD_, lD_, hD_ = mk(X, Yi, bvec)
    WD = fitfull(lD_)
    g0_, l0_, _ = mk(X, Yi, torch.zeros_like(bvec))
    W0c = fitfull(l0_)
    res = dict(
        kind="op",
        ds=ds,
        seed=seed,
        lam=lam,
        sigma=sigma,
        acc_D=acc(WD),
        acc_clean=acc(W0c),
        norm=WD.norm().item(),
        gradD=gD_(WD).norm().item(),
        norm_clean=W0c.norm().item(),
        dist_clean=(WD - W0c).norm().item(),
        rows=[],
    )
    for k in ([54] if SMOKE else [10, 54, 540, int(round(0.1 * N))]):
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[N - k :] = False
        Xr, Yr = X[keep], Yi[keep]
        n2 = N - k
        grad, loss, hvp = mk(Xr, Yr, bvec, lam * N / n2 if fixreg else None)
        tau = lam * s_out * 0.2681 if fresh else tscale * sigma * 1.0 / (cdel * n2)
        g0 = grad(WD).norm().item()
        Z0 = torch.zeros_like(WD)
        row = dict(k=k, tau=tau, tscale=tscale, fixreg=fixreg, g0=g0, eps_no_removal=cdel * g0 * n2 / sigma)
        capgd = 300 if SMOKE else 6000
        for name, fn in (
            ("gd", lambda W0: run_gd(grad, W0, tau, capgd)),
            ("lbfgs", lambda W0: run_lbfgs(grad, loss, W0, tau, 600)),
            ("newton", lambda W0: run_newton(grad, hvp, W0, tau, 600)),
        ):
            Wu, pu, oku = fn(WD)
            Wz, pz, okz = fn(Z0)
            row[name] = dict(
                unlearn=pu,
                ok_u=oku,
                retrain=pz,
                ok_r=okz,
                acc_u=acc(Wu),
                acc_r=acc(Wz),
                dist=(Wu - Wz).norm().item(),
                eps_u=cdel * grad(Wu).norm().item() * n2 / sigma,
            )
        if fresh:
            Wn, _, _ = run_newton(grad, hvp, WD, tau, 600)
            row.update(
                s_out=s_out,
                acc_noisy=sum(
                    acc(Wn + s_out * torch.randn(Wn.shape, generator=gen, dtype=F64).to(Wn.device))
                    for _ in range(10)
                )
                / 10,
                acc_exact=acc(Wn),
            )
        res["rows"].append(row)
    return res


def job_map(ds, seed, p, d):
    """Regime map: for one lam, accuracy, GD retraining cost, and for each k and noise level s_rel the certified steps with the
    gradient bound (Thm 2b), the curvature-aware bound (Thm 8, 10 CG iterations, certified truncation) and the worst case,
    plus the accuracy after the certified noisy fine-tune. No retraining of w_R (bounds only)."""
    lam = p[0]
    F64 = torch.float64
    C = d.ncls
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt).float()
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    obj = lambda A, Y, W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum()
    W = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [W],
        lr=1.0,
        max_iter=100 if SMOKE else 4000,
        tolerance_grad=1e-10,
        tolerance_change=1e-15,
        history_size=30,
        line_search_fn="strong_wolfe",
    )

    def cl():
        opt.zero_grad()
        l = obj(X, Yi, W)
        l.backward()
        return l

    opt.step(cl)
    WD = W.detach()
    acc = lambda Wm: ((Xt @ Wm.float()).argmax(1) == d.Yt).float().mean().item()
    Xf = X.float()
    aD = acc(WD)

    def gradf(A, Y, Wm):
        Pm = torch.softmax(A @ Wm, 1)
        Pm[torch.arange(len(Y), device=A.device), Y] -= 1
        return A.t() @ Pm / len(Y) + lam * Wm

    Wc = torch.zeros(dim, C, device=X.device)
    r002 = r005 = None
    Tmax = 400 if SMOKE else 40000
    for t in range(1, Tmax + 1):
        Wc = Wc - lr * gradf(Xf, Yi, Wc)
        if t % 5 == 0 or t < 20:
            a = acc(Wc)
            if r005 is None and a >= aD - 0.005:
                r005 = t
            if a >= aD - 0.002:
                r002 = t
                break
    res = dict(
        kind="map",
        ds=ds,
        seed=seed,
        lam=lam,
        c=c,
        acc_D=aD,
        norm=WD.norm().item(),
        retrain_002=r002,
        retrain_005=r005,
        rows=[],
    )
    gen = gen_for(h("map", ds, seed, lam))
    cg = torch.Generator().manual_seed(h("mapc", ds, seed, lam))
    for k in ([54] if SMOKE else [10, 54, 540, int(round(0.1 * N))]):
        keep = torch.ones(N, dtype=torch.bool, device=X.device)
        keep[torch.randperm(N, generator=cg)[:k].to(X.device)] = False
        Xr, Yr = X[keep], Yi[keep]
        n2 = N - k
        Pr = torch.softmax(Xr @ WD, 1)
        Rm = Pr.clone()
        Rm[torch.arange(n2, device=X.device), Yr] -= 1
        g = Xr.t() @ Rm / n2 + lam * WD
        gn = g.norm().item()
        r0 = gn / lam
        rb = r0
        phi = (1 - math.exp(-G * rb)) / (G * rb)
        x = torch.zeros_like(g)
        r = g.clone()
        pdir = r.clone()
        rs = (r * r).sum()
        for it in range(10):
            Z = Xr @ pdir
            Ap = lam * pdir + phi * (Xr.t() @ (Pr * Z - Pr * (Pr * Z).sum(1, keepdim=True)) / n2)
            a = rs / (pdir * Ap).sum()
            x = x + a * pdir
            r = r - a * Ap
            rs2 = (r * r).sum()
            pdir = r + (rs2 / rs) * pdir
            rs = rs2
        rb = min(r0, math.sqrt(max((g * x).sum().item() + rs.item() / lam, 0.0) / lam))
        wc = 2 * k * G / (lam * N)
        Xrf, cells = Xr.float(), []
        for s_rel in (0.03, 0.1, 0.3, 1.0):
            s_abs = s_rel * WD.norm().item() / math.sqrt(dim * C)
            thr = 2 * s_abs**2 * RHO_EPS1
            sig = s_abs * math.sqrt(1 - c * c)
            need = lambda Delta: max(1, math.ceil(math.log(thr / (Delta**2 + thr)) / (2 * math.log(c))))
            Ks = need(rb)
            cell = dict(s_rel=s_rel, K_dd=need(r0), K_sc=Ks, K_worst=need(wc))
            if Ks <= (300 if SMOKE else 30000):
                Wu = WD.float().clone()
                for t in range(Ks):
                    Wu = (
                        Wu
                        - lr * gradf(Xrf, Yr, Wu)
                        + sig * torch.randn(Wu.shape, device=Wu.device, generator=gen)
                    )
                cell["acc_unl"] = acc(Wu)
            cells.append(cell)
        res["rows"].append(dict(k=k, delta_dd=r0, delta_sc=rb, delta_worst=wc, cells=cells))
    return res


def job_local(ds, seed, p, d):
    """Is the paper's (non-convex) network locally a contraction after training? Train on D and on D minus k samples with
    identical init / batch order (as job_stab), then run NOISELESS full-batch GD with weight decay lam on the retain set from
    both models and track |A_t - B_t| / |A_0 - B_0|. A lam-strongly-convex basin would give <= (1 - gam*lam)^t. Also the same
    from w_D and a retrained model with a DIFFERENT seed (different basin), and the retain loss / accuracy along the way.
    """
    k, lam, gam = p
    ep, lr0 = TRAIN[ds]
    N = len(d.pool)
    if SMOKE:
        ep = 1

    def train(mask, sd):
        torch.manual_seed(sd * 13 + 5)
        m = make_model(ds, d.ncls).to(DEV)
        gen = gen_for(sd * 17 + 3)
        spe = d.steps_per_epoch("all")
        total = spe * ep
        step = 0
        for _ in range(ep):
            for xb, yb, idx in d.batches("all", 128, gen, with_idx=True):
                l = F.cross_entropy(m(xb), yb, reduction="none")
                if mask:
                    w = (idx < N - k).float()
                    loss = (l * w).sum() / w.sum().clamp(min=1.0)
                else:
                    loss = l.mean()
                gr = torch.autograd.grad(loss, list(m.parameters()))
                cur = onecycle(step, total, lr0)
                with torch.no_grad():
                    for q, g in zip(m.parameters(), gr):
                        q.add_(g + WD * q, alpha=-cur)
                step += 1
        return m

    mD = train(False, seed)
    mR = train(True, seed)
    mR2 = train(True, seed + 1000)
    Xr = d.nrm(d.pool[: N - k])
    Yr = d.ypool[: N - k]

    def gd_pair(mA, mB, T, marks):
        A = make_model(ds, d.ncls).to(DEV)
        B = make_model(ds, d.ncls).to(DEV)
        setflat(A, flat(mA))
        setflat(B, flat(mB))
        d0 = (flat(A) - flat(B)).norm().item()
        out = {}
        for t in range(1, T + 1):
            for m in (A, B):
                loss = F.cross_entropy(m(Xr), Yr)
                gr = torch.autograd.grad(loss, list(m.parameters()))
                with torch.no_grad():
                    for q, g in zip(m.parameters(), gr):
                        q.add_(g + lam * q, alpha=-gam)
            if t in marks:
                out[t] = dict(
                    ratio=(flat(A) - flat(B)).norm().item() / d0,
                    bound=(1 - gam * lam) ** t,
                    loss=F.cross_entropy(A(Xr), Yr).item(),
                    accA=evaluate(A, d.Xt, d.Yt)[0],
                    accB=evaluate(B, d.Xt, d.Yt)[0],
                    normA=flat(A).norm().item(),
                )
        return d0, out

    T = 60 if SMOKE else 3000
    marks = (1, 10, 30, 60) if SMOKE else (1, 10, 30, 100, 300, 1000, 3000)
    d_same, c_same = gd_pair(mD, mR, T, marks)
    d_diff, c_diff = gd_pair(mD, mR2, T, marks)
    return dict(
        kind="local",
        ds=ds,
        seed=seed,
        k=k,
        lam=lam,
        gam=gam,
        dim=flat(mD).numel(),
        norm=flat(mD).norm().item(),
        accD=evaluate(mD, d.Xt, d.Yt)[0],
        accR=evaluate(mR, d.Xt, d.Yt)[0],
        d_same=d_same,
        d_diff=d_diff,
        same=c_same,
        diff=c_diff,
    )


def job_opseq(ds, seed, p, d):
    """Sequential deletion requests under the final-gradient certificate (Theorem 9): R successive requests of k samples each
    (random, or all from one class), each served by warm-started L-BFGS until the measured retain-gradient norm of the sum
    objective is <= sigma*eps/c for the CURRENT retain set. Records passes per request, accuracy, and the distance to the exact
    retrained minimiser at checkpoints (the gradient is measured directly each time, so nothing accumulates).
    """
    lam, sigma, k, mode = p
    F64 = torch.float64
    C = d.ncls
    cdel = math.sqrt(2 * math.log(1.5 / 1e-5))

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    gen = torch.Generator().manual_seed(h("opseq", ds, seed, sigma))
    bvec = (sigma * torch.randn(dim, C, generator=gen, dtype=F64)).to(X.device)
    acc = lambda W: ((Xt @ W).argmax(1) == d.Yt).float().mean().item()

    def mk(A, Y):
        n = len(Y)

        def grad(W):
            Pm = torch.softmax(A @ W, 1)
            Pm[torch.arange(n, device=A.device), Y] -= 1
            return A.t() @ Pm / n + lam * W + bvec / n

        loss = lambda W: F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum() + (bvec * W).sum() / n
        return grad, loss

    def solve(grad, loss, W0, tau, cap, chunk):
        W = W0.clone().requires_grad_(True)
        calls = [0]
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=chunk,
            history_size=30,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-14,
            tolerance_change=1e-18,
        )

        def cl():
            opt.zero_grad()
            l = loss(W)
            l.backward()
            calls[0] += 1
            return l

        g0 = grad(W.detach()).norm().item()
        calls[0] += 1
        if g0 <= tau:
            return W.detach(), 1, g0
        while calls[0] < cap:
            before = calls[0]
            opt.step(cl)
            gn = grad(W.detach()).norm().item()
            calls[0] += 1
            if gn <= tau or calls[0] == before + 1:
                break
        return W.detach(), calls[0], g0

    keep = torch.ones(N, dtype=torch.bool, device=X.device)
    g, l = mk(X, Yi)
    WD, _, _ = solve(g, l, torch.zeros(dim, C, device=X.device, dtype=F64), 1e-12, 6000, 4000)
    order = (
        torch.randperm(N, generator=gen)
        if mode == "rand"
        else (Yi.cpu() == 0).nonzero().flatten()[torch.randperm(int((Yi == 0).sum()), generator=gen)]
    )
    R = 3 if SMOKE else min(40, len(order) // k)
    res = dict(kind="opseq", ds=ds, seed=seed, lam=lam, sigma=sigma, k=k, mode=mode, acc0=acc(WD), rows=[])
    W = WD
    for j in range(R):
        keep[order[j * k : (j + 1) * k].to(X.device)] = False
        n2 = int(keep.sum())
        g, l = mk(X[keep], Yi[keep])
        tau = sigma * 1.0 / (cdel * n2)
        W, passes, g0 = solve(g, l, W, tau, 400, 4)
        row = dict(
            j=j + 1,
            deleted=(j + 1) * k,
            passes=passes,
            eps_before=cdel * g0 * n2 / sigma,
            eps_after=cdel * g(W).norm().item() * n2 / sigma,
            acc=acc(W),
        )
        if (j + 1) in (1, 5, 10, 20, 40) or j == R - 1:
            Wr, pr, _ = solve(g, l, torch.zeros_like(W), tau, 400, 4)
            Wx, _, _ = solve(g, l, W, 1e-12, 6000, 4000)
            row.update(
                retrain_passes=pr,
                acc_retrain=acc(Wr),
                dist_exact=(W - Wx).norm().item(),
                norm=Wx.norm().item(),
            )
        res["rows"].append(row)
    return res


def job_opaudit(ds, seed, p, d):
    """Monte-Carlo audit of Theorem 9 in "b-space". For R draws of b: train w_D(b) on a subset of n0 samples, apply the removal
    (mode "none": output w_D(b) itself; mode "gd": plain GD steps on the retain objective until the gradient passes tau), and
    map the output back to bhat = -grad G_R(w) (the perturbation for which w would be the exact retrain minimiser), so
    bhat = b - u with u the retain-gradient residual. The retrained model's bhat is b itself ~ N(0, sigma^2 I), so no retraining
    is needed. The theorem's claim is that bhat is indistinguishable from N(0, sigma^2 I) up to a shift of norm <= |u|.
    Records |u| over draws, the projection of bhat and of b on the mean-residual direction (mean shift, variance, skewness,
    kurtosis), the dependence of u on b, and an empirical lower bound on eps from threshold tests on the projection.
    """
    lam, sigma, k, mode = p
    F64 = torch.float64
    C = d.ncls
    cdel = math.sqrt(2 * math.log(1.5 / 1e-5))
    n0 = 2000 if SMOKE else 6000
    R = 60 if SMOKE else 1500

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))[:n0]
    Yi = d.ypool[:n0]
    N, dim = X.shape
    Xr, Yr = X[: N - k], Yi[: N - k]
    n2 = N - k
    nreg = N if "fix" in mode else n2  # "fix": the sum regulariser stays lam*N after the deletion
    mode = mode.replace("fix", "")
    oh = torch.zeros(N, C, device=X.device, dtype=F64)
    oh[torch.arange(N, device=X.device), Yi] = 1

    def gsum(A, O, W, n):  # gradient of  sum CE + lam n/2 |W|^2  (no b)
        return A.t() @ (torch.softmax(A @ W, 1) - O) + lam * n * W

    def fit(b, W0):
        W = W0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=150,
            tolerance_grad=1e-9,
            tolerance_change=1e-14,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = F.cross_entropy(X @ W, Yi) + lam / 2 * W.pow(2).sum() + (b * W).sum() / N
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    gen = torch.Generator().manual_seed(h("opaudit", ds, seed, lam, sigma, k))
    Z0 = torch.zeros(dim, C, device=X.device, dtype=F64)
    W00 = fit(Z0, Z0)
    u0 = gsum(Xr, oh[:n2], W00, nreg)
    uhat = u0 / u0.norm()  # residual direction at b = 0
    tau = sigma * 1.0 / cdel
    L = 0.5 + lam
    lr = 2.0 / ((L + lam) * n2)
    pb, pbh, un, ucos, steps, Wprev = [], [], [], [], [], W00

    def remove(W, b):
        t = 0
        if mode.endswith("gd"):
            while True:
                g = gsum(Xr, oh[:n2], W, nreg) + b
                if g.norm().item() <= tau or t >= 3000:
                    break
                W = W - lr * g
                t += 1
        elif mode.endswith("newton"):  # Newton-CG on the sum objective of D_R until the gradient passes tau
            while t < 60:
                g = gsum(Xr, oh[:n2], W, nreg) + b
                gn = g.norm().item()
                t += 1
                if gn <= tau:
                    break
                Pr = torch.softmax(Xr @ W, 1)
                x = torch.zeros_like(g)
                r = -g.clone()
                pd = r.clone()
                rs = (r * r).sum()
                for it in range(100):
                    Zm = Xr @ pd
                    Ap = Xr.t() @ (Pr * Zm - Pr * (Pr * Zm).sum(1, keepdim=True)) + lam * nreg * pd
                    t += 1
                    a = rs / (pd * Ap).sum()
                    x = x + a * pd
                    r = r - a * Ap
                    rs2 = (r * r).sum()
                    if rs2.sqrt().item() <= 0.5 * tau:
                        break
                    pd = r + (rs2 / rs) * pd
                    rs = rs2
                W = W + x
        return W, t

    if mode.startswith(
        "pilot"
    ):  # estimate the mean residual direction on 200 separate draws (not used in the statistics)
        acc_u = torch.zeros_like(u0)
        for r in range(20 if SMOKE else 200):
            b = (sigma * torch.randn(dim, C, generator=gen, dtype=F64)).to(X.device)
            Wf = fit(b, Wprev)
            Wprev = Wf
            W, _ = remove(Wf, b)
            acc_u += gsum(Xr, oh[:n2], W, nreg) + b
        uhat = acc_u / acc_u.norm()
    usum = torch.zeros_like(u0)
    for r in range(R):
        b = (sigma * torch.randn(dim, C, generator=gen, dtype=F64)).to(X.device)
        Wf = fit(b, Wprev)
        Wprev = Wf
        W, t = remove(Wf, b)
        u = gsum(Xr, oh[:n2], W, nreg) + b  # residual of the sum objective on D_R
        bh = b - u  # = -grad G_R(W)
        usum += u
        pb.append((b * uhat).sum().item())
        pbh.append((bh * uhat).sum().item())
        un.append(u.norm().item())
        ucos.append((u * uhat).sum().item() / u.norm().item())
        steps.append(t)
    a = np.array(pbh)
    bb = np.array(pb)
    una = np.array(un)
    gen2 = np.random.default_rng(h("opaudit2", ds, seed, lam, sigma, k))
    ref = gen2.normal(0, sigma, size=len(a))
    mom = lambda x: (
        float(np.mean(((x - x.mean()) / x.std()) ** 3)),
        float(np.mean(((x - x.mean()) / x.std()) ** 4)),
    )
    e_lb, _ = eps_lower_bound(a, ref)
    e_lb2, _ = eps_lower_bound(ref, a)
    return dict(
        kind="opaudit",
        ds=ds,
        seed=seed,
        lam=lam,
        sigma=sigma,
        k=k,
        mode=mode,
        fixreg=(nreg == N),
        n0=N,
        R=R,
        tau=tau,
        u_meanvec=float((usum / R).norm().item()),
        u_mean=float(una.mean()),
        u_max=float(una.max()),
        u_cv=float(una.std() / una.mean()),
        u_cos=float(np.mean(ucos)),
        steps=float(np.mean(steps)),
        shift=float(a.mean()),
        sd_bhat=float(a.std()),
        sd_b=float(bb.std()),
        corr_u_b=float(np.corrcoef(bb - a, bb)[0, 1]),
        skew_kurt=mom(a),
        mu_hat=float(abs(a.mean()) / a.std()),
        mu_claim=float(una.max() / sigma),
        eps_claim=float(cdel * una.max() / sigma),
        eps_lb=float(max(e_lb, e_lb2)),
    )


def job_nscale(ds, seed, p, d):
    """Scaling with the dataset size n (subsets of the pool). For each n: clean model, GD retraining steps (to within 0.002
    accuracy), and for forget sets of 54 samples / 1% / 10%: (i) paper-style certificate: gradient-bound Delta and noisy steps
    K at s=0.3; (ii) objective perturbation at a FIXED relative level s_OP = sigma sqrt(p)/(lam n |w|) = 0.3: eps with no
    removal, and Newton-CG passes to eps=1 from the trained model and from zero."""
    lam = p[0]
    F64 = torch.float64
    C = d.ncls
    cdel = math.sqrt(2 * math.log(1.5 / 1e-5))
    G = math.sqrt(2.0)

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    Xall = nz(d.nrm(d.pool))
    Yall = d.ypool
    Xt = nz(d.Xt)
    dim = Xall.shape[1]
    pp = dim * C
    L = 0.5 + lam
    lr = 2.0 / (L + lam)
    c = (L - lam) / (L + lam)
    acc = lambda W: ((Xt @ W).argmax(1) == d.Yt).float().mean().item()
    gen = torch.Generator().manual_seed(h("nscale", ds, seed, lam))
    res = dict(kind="nscale", ds=ds, seed=seed, lam=lam, p=pp, rows=[])

    def mk(A, Y, b):
        n = len(Y)

        def grad(W):
            Pm = torch.softmax(A @ W, 1)
            Pm[torch.arange(n, device=A.device), Y] -= 1
            return A.t() @ Pm / n + lam * W + b / n

        def hvp(W):
            Pr = torch.softmax(A @ W, 1)

            def f(V):
                Z = A @ V
                return A.t() @ (Pr * Z - Pr * (Pr * Z).sum(1, keepdim=True)) / n + lam * V

            return f

        return grad, hvp

    def fit(A, Y, b):
        n = len(Y)
        W = torch.zeros(dim, C, device=A.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [W],
            lr=1.0,
            max_iter=100 if SMOKE else 3000,
            tolerance_grad=1e-10,
            tolerance_change=1e-15,
            history_size=30,
            line_search_fn="strong_wolfe",
        )

        def cl():
            opt.zero_grad()
            l = F.cross_entropy(A @ W, Y) + lam / 2 * W.pow(2).sum() + (b * W).sum() / n
            l.backward()
            return l

        opt.step(cl)
        return W.detach()

    def newton(grad, hvp, W0, tau, cap=400):
        W = W0.clone()
        passes = 0
        while passes < cap:
            g = grad(W)
            passes += 1
            gn = g.norm().item()
            if gn <= tau:
                return passes
            Hf = hvp(W)
            passes += 1
            x = torch.zeros_like(g)
            r = -g.clone()
            pd = r.clone()
            rs = (r * r).sum()
            for it in range(200):
                Ap = Hf(pd)
                passes += 1
                a = rs / (pd * Ap).sum()
                x = x + a * pd
                r = r - a * Ap
                rs2 = (r * r).sum()
                if rs2.sqrt().item() <= max(0.5 * tau, 0.1 * gn * min(1.0, math.sqrt(gn))):
                    break
                pd = r + (rs2 / rs) * pd
                rs = rs2
            W = W + x
        return passes

    Ntot = len(Yall)
    for n in ([2000, 4000] if SMOKE else [3000, 6000, 12000, 24000, Ntot]):
        idx = torch.randperm(Ntot, generator=gen)[:n].to(Xall.device)
        X, Yi = Xall[idx], Yall[idx]
        zb = torch.zeros(dim, C, device=X.device, dtype=F64)
        W0 = fit(X, Yi, zb)
        a0 = acc(W0)
        wn = W0.norm().item()
        g0f, _ = mk(X, Yi, zb)
        Wc = torch.zeros_like(W0)
        rgd = None
        for t in range(1, (300 if SMOKE else 6000) + 1):
            Wc = Wc - lr * g0f(Wc)
            if t % 5 == 0 and acc(Wc) >= a0 - 0.002:
                rgd = t
                break
        sigma = 0.3 * lam * n * wn / math.sqrt(pp)
        b = (sigma * torch.randn(dim, C, generator=gen, dtype=F64)).to(X.device)
        Wb = fit(X, Yi, b)
        row = dict(
            n=n,
            acc=a0,
            norm=wn,
            retrain_gd=rgd,
            sigma=sigma,
            acc_op=acc(Wb),
            shift_op=(Wb - W0).norm().item(),
            cells=[],
        )
        s_abs = 0.3 * wn / math.sqrt(pp)
        thr = 2 * s_abs**2 * RHO_EPS1
        for name, k in (("k54", 54), ("1pct", max(1, n // 100)), ("10pct", n // 10)):
            Xr, Yr = X[: n - k], Yi[: n - k]
            n2 = n - k
            gr0, _ = mk(Xr, Yr, zb)
            ddb = gr0(W0).norm().item() / lam
            K = max(1, math.ceil(math.log(thr / (ddb**2 + thr)) / (2 * math.log(c))))
            grad, hvp = mk(Xr, Yr, b)
            tau = sigma / (cdel * n2)
            eps0 = cdel * grad(Wb).norm().item() * n2 / sigma
            row["cells"].append(
                dict(
                    name=name,
                    k=k,
                    delta_dd=ddb,
                    K_dd=K,
                    eps0=eps0,
                    newton_unlearn=newton(grad, hvp, Wb, tau),
                    newton_retrain=newton(grad, hvp, torch.zeros_like(Wb), tau),
                )
            )
        res["rows"].append(row)
    return res


def job_hidden(ds, seed, p, d):
    """Is knowledge hidden in the weights after GradClip unlearning?  Forget set = all of class 0.
    Starts: D (trained on all classes), R (trained without class 0), U (untrained). Same noise and batches for the three starts.
    Noise divided by nk (nk=1: paper's implemented noise; larger = weaker guarantee; inf = clipping only). Attacks on the weights:
      raw      : test accuracy as released
      rescale  : multiply all weights by the alpha (grid) that is best on validation
      probe    : ridge classifier on standardised last-hidden activations, fitted on 10k labelled samples of all classes
      relearn  : rescale to |w_D|, then SGD (lr 0.06, b 128) on all classes; accuracy and class-0 recall after 10/30/100/300 steps
      cos      : cosine with w_D"""
    import copy

    B = p[0]
    key = "mnist" if ds.startswith("mnist") else ds
    lam, C1, g, C0 = GC[key][B]
    T, s0 = gc_T_sigma(lam, C1, g, C0)
    ep, lr = TRAIN[ds]
    keep = d.ypool != 0
    d2 = copy.copy(d)
    d2.pool = d.pool[keep]
    d2.ypool = d.ypool[keep]
    d2.nr = int(keep.sum())

    def train(data, sd):
        torch.manual_seed(sd)
        m = make_model(ds, d.ncls).to(DEV)
        return flat(sgd_epochs(m, data, "all", ep, lr, WD, gen_for(sd + 1)))

    wD = train(d, 100 + seed).clone()
    wR = train(d2, 200 + seed).clone()
    wU = flat(fresh(ds, d, 300 + seed)).clone()
    m = make_model(ds, d.ncls).to(DEV)
    c0 = d.Yt == 0
    nD = wD.norm().item()

    @torch.no_grad()
    def both(v):
        setflat(m, v)
        pr = m(d.Xt).argmax(1)
        return (pr == d.Yt).float().mean().item(), (pr[c0] == 0).float().mean().item()

    last = [x for x in m.modules() if isinstance(x, nn.Linear)][-1]

    @torch.no_grad()
    def feats(X):
        out = []
        hk = last.register_forward_pre_hook(lambda _m, i: out.append(i[0]))
        m(X)
        hk.remove()
        return out[0].double()

    ip = torch.randperm(len(d.pool), generator=torch.Generator().manual_seed(seed))[:10000].to(DEV)
    Xp, Yp = d.nrm(d.pool[ip]), d.ypool[ip]

    def attacks(v, ns):
        raw, raw0 = both(v)
        best = (-1.0, 1.0)
        for a in (0.3, 1, 3, 10, 30, 100, 300, 1000, 3000):
            setflat(m, v * a)
            va = evaluate(m, d.Xv, d.Yv)[0]
            if va > best[0]:
                best = (va, a)
        rs, rs0 = both(v * best[1])
        setflat(m, v * (nD / v.norm()))
        H, Ht = feats(Xp), feats(d.Xt)
        mu, sd = H.mean(0), H.std(0).clamp_min(1e-12)
        A = torch.cat([(H - mu) / sd, torch.ones(len(H), 1, device=H.device, dtype=H.dtype)], 1)
        At = torch.cat([(Ht - mu) / sd, torch.ones(len(Ht), 1, device=H.device, dtype=H.dtype)], 1)
        W = torch.linalg.solve(
            A.t() @ A + 1e-2 * len(A) * 1e-3 * torch.eye(A.shape[1], device=H.device, dtype=H.dtype),
            A.t() @ F.one_hot(Yp, d.ncls).double(),
        )
        pr = (At @ W).argmax(1)
        probe, probe0 = (pr == d.Yt).float().mean().item(), (pr[c0] == 0).float().mean().item()
        setflat(m, v * (nD / v.norm()))
        rl = {}
        it = itertools.chain.from_iterable(d.batches("all", 128, gen_for(ns + 7)) for _ in itertools.count())
        for t in range(1, 301):
            xb, yb = next(it)
            gr = torch.autograd.grad(F.cross_entropy(m(xb), yb), list(m.parameters()))
            with torch.no_grad():
                for q, gg in zip(m.parameters(), gr):
                    q.add_(gg, alpha=-0.06)
            if t in (10, 30, 100, 300):
                w_ = flat(m).clone()
                rl[t] = both(w_)
                setflat(m, w_)
        return dict(
            raw=raw,
            raw0=raw0,
            rescale=rs,
            rescale0=rs0,
            alpha=best[1],
            probe=probe,
            probe0=probe0,
            cosD=(v @ wD / (v.norm() * nD)).item(),
            relearn=rl,
        )

    res = dict(
        kind="hidden",
        ds=ds,
        seed=seed,
        B=B,
        T=T,
        sigma=s0,
        C0=C0,
        dim=len(wD),
        norm=nD,
        rows=[],
        base={n: attacks(w, h("hid", seed)) for n, w in (("D", wD), ("R", wR), ("U", wU))},
    )
    for nk in ((1.0, 1e12) if SMOKE else (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4, 1e12)):
        for rep in range(1 if SMOKE else 3):
            ns = h("hid", ds, seed, B, rep)
            row = dict(nk=nk, rep=rep, rho=float(gc_rho(lam, C1, g, C0, T, s0 / nk)))
            for n, w in (("D", wD), ("R", wR), ("U", wU)):
                setflat(m, w)
                run_gc(m, d2, lam, C1, g, C0, T, s0 / nk, gen_for(ns))
                row[n] = attacks(flat(m).clone(), ns)
            res["rows"].append(row)
    return res


def job_lira(ds, seed, p, d):
    """Offline LiRA (Carlini et al. 2022) against plain fine-tuning on the retain set. NS shadow models, each trained on a random half of the
    pool with the target's recipe. Score of a sample = (margin under the attacked model - mean over shadows that did not see it) / their std.
    Members = forget samples, non-members = test samples (for these a random half of the shadows is used, to match the count).
    Attacked: D (full), D fine-tuned B epochs, R (retain only). Also the plain loss AUC on the same models."""
    import copy

    NS, Bs = p[:2]
    ep, lr = TRAIN[ds]
    n = len(d.pool)
    g = torch.Generator().manual_seed(h("lira", ds, seed))
    nf = n - d.nr
    X = torch.cat([d.Xf, d.Xt])
    Y = torch.cat([d.Yf, d.Yt])
    m = make_model(ds, d.ncls).to(DEV)

    @torch.no_grad()
    def margin(v):
        setflat(m, v)
        o = torch.cat([m(X[i : i + 4096]) for i in range(0, len(X), 4096)]).double()
        t = o.gather(1, Y[:, None])[:, 0]
        return t - torch.logsumexp(o.scatter(1, Y[:, None], -1e9), 1)

    def fit(keep, sd, v0=None, epochs=None, peak=None):
        dd = copy.copy(d)
        dd.pool = d.pool[keep]
        dd.ypool = d.ypool[keep]
        dd.nr = len(dd.pool)
        torch.manual_seed(sd)
        mm = make_model(ds, d.ncls).to(DEV)
        if v0 is not None:
            setflat(mm, v0)
        return flat(sgd_epochs(mm, dd, "all", epochs or ep, peak or lr, WD, gen_for(sd + 1)))

    M, O = [], []
    for i in range(NS):
        kp = torch.rand(n, generator=g) < 0.5
        M.append(margin(fit(kp.to(DEV), 5000 + 100 * seed + i)))
        O.append(torch.cat([~kp[d.nr :], torch.rand(len(d.Yt), generator=g) < 0.5]).to(DEV))
    M, O = torch.stack(M), torch.stack(O).double()
    c = O.sum(0)
    mu = (M * O).sum(0) / c.clamp_min(1)
    sdv = (((M - mu) ** 2 * O).sum(0) / (c - 1).clamp_min(1)).sqrt()
    sdv = (sdv**2 + sdv[c > 2].median() ** 2).div(2).sqrt()
    ok = c >= 3

    def auc(z):
        a, b = z[:nf][ok[:nf]], z[nf:][ok[nf:]]
        b = b.sort().values
        r = torch.searchsorted(b, a, right=False) + torch.searchsorted(b, a, right=True)
        q = {f: (a > torch.quantile(b, 1 - f)).double().mean().item() for f in (0.01, 0.001)}
        return dict(auc=(r.double().mean() / (2 * len(b))).item(), tpr01=q[0.01], tpr001=q[0.001])

    al = torch.ones(n, dtype=torch.bool, device=DEV)
    rt = al.clone()
    rt[d.nr :] = False
    wD, wR = fit(al, 100 + seed), fit(rt, 200 + seed)

    def rep(v):
        z = margin(v)
        setflat(m, v)
        return dict(
            lira=auc((z - mu) / sdv),
            loss=auc(z),
            test=evaluate(m, d.Xt, d.Yt)[0],
            forget=evaluate(m, d.Xf, d.Yf)[0],
        )

    rows = [dict(m="D", **rep(wD)), dict(m="R", **rep(wR))]
    for B in Bs:
        rows.append(dict(m="ft%d" % B, **rep(fit(rt, 300 + seed, wD, B, POST_LR))))
    if (
        len(p) > 2 and p[2] == "layers"
    ):  # re-initialise the listed layers and train only them on the retain set; the others stay as released

        def layerfit(v, which, sd, ep=ep):
            torch.manual_seed(sd)
            mm = make_model(ds, d.ncls).to(DEV)
            Ls = [x for x in mm.modules() if isinstance(x, (nn.Linear, nn.Conv2d))]
            ini = [(x.weight.data.clone(), x.bias.data.clone()) for x in Ls]
            setflat(mm, v)
            ps = []
            for j in which:
                Ls[j].weight.data, Ls[j].bias.data = ini[j]
                ps += [Ls[j].weight, Ls[j].bias]
            dd = copy.copy(d)
            dd.pool = d.pool[rt]
            dd.ypool = d.ypool[rt]
            dd.nr = len(dd.pool)
            gg = gen_for(sd + 1)
            tot = ep * (dd.nr // 128)
            st = 0
            for _ in range(ep):
                for xb, yb in dd.batches("all", 128, gg):
                    gr = torch.autograd.grad(F.cross_entropy(mm(xb), yb), ps)
                    e_ = onecycle(st, tot, lr)
                    st += 1
                    with torch.no_grad():
                        for q, x in zip(ps, gr):
                            q.add_(x + WD * q, alpha=-e_)
            return flat(mm)

        nl = len([x for x in m.modules() if isinstance(x, (nn.Linear, nn.Conv2d))])
        if (
            len(p) > 3
        ):  # short budgets: redo layer 1 vs redo everything (= retraining), same epochs, schedule and learning rate
            for B in p[3]:
                for nm, which in (("first", (0,)), ("all", tuple(range(nl)))):
                    rows.append(dict(m="%s_B%d" % (nm, B), **rep(layerfit(wD, which, 600 + seed, B))))
            return dict(kind="lira", ds=ds, seed=seed, NS=NS, rows=rows)
        for which in [(j,) for j in range(nl)] + (
            [tuple(range(nl - 1)), tuple(range(1, nl))] if nl > 2 else []
        ):
            rows.append(
                dict(m="redo" + "".join(str(j + 1) for j in which), **rep(layerfit(wD, which, 500 + seed)))
            )
        return dict(kind="lira", ds=ds, seed=seed, NS=NS, rows=rows)
    if (
        len(p) > 2
    ):  # last-layer unlearning: keep the features, re-initialise the last linear layer, train only it on the retain set (exact head retraining)

        def headfit(v, sd):
            torch.manual_seed(sd)
            mm = make_model(ds, d.ncls).to(DEV)
            L_ = [x for x in mm.modules() if isinstance(x, nn.Linear)][-1]
            ini = (L_.weight.data.clone(), L_.bias.data.clone())
            setflat(mm, v)
            L_.weight.data, L_.bias.data = ini
            o_ = []
            hk = L_.register_forward_pre_hook(lambda _m, i: o_.append(i[0].detach()))
            with torch.no_grad():
                [mm(d.nrm(d.pool[i : i + 4096])) for i in range(0, d.nr, 4096)]
            hk.remove()
            Z = torch.cat(o_)[: d.nr]
            Yr = d.ypool[: d.nr]
            gg = gen_for(sd + 1)
            tot = ep * (d.nr // 128)
            st = 0
            for _ in range(ep):
                for ix in torch.randperm(d.nr, device=DEV, generator=gg)[: d.nr // 128 * 128].view(-1, 128):
                    gr = torch.autograd.grad(F.cross_entropy(L_(Z[ix]), Yr[ix]), [L_.weight, L_.bias])
                    e_ = onecycle(st, tot, lr)
                    st += 1
                    with torch.no_grad():
                        for q, x in zip((L_.weight, L_.bias), gr):
                            q.add_(x + WD * q, alpha=-e_)
            return flat(mm)

        rows += [
            dict(m="Dhead", **rep(headfit(wD, 400 + seed))),
            dict(m="Rhead", **rep(headfit(wR, 400 + seed))),
        ]
    return dict(kind="lira", ds=ds, seed=seed, NS=NS, rows=rows)


def job_rtacc(ds, seed, p, d):
    """Fair retraining baseline: exact retraining from zero on the retain set (no certificate needed), passes until test accuracy is within 0.002 / 0.005 of
    the converged value - first time, and from when on it stays there. One trajectory per optimiser; every gradient, Hessian-vector product and
    line-search evaluation counts as a pass; the accuracy checks are free."""
    lam = p[0]
    F64 = torch.float64
    C = d.ncls

    def nz(A):
        Z = A.flatten(1).double()
        Z = torch.cat([Z, torch.ones(len(Z), 1, device=Z.device, dtype=F64)], 1)
        return Z / Z.norm(dim=1, keepdim=True)

    X = nz(d.nrm(d.pool))
    Yi = d.ypool
    N, dim = X.shape
    Xt = nz(d.Xt)
    rows = []
    acc = lambda W: ((Xt @ W).argmax(1) == d.Yt).float().mean().item()
    for k in (54, 540, int(round(0.1 * N))):
        A, Y = X[: N - k], Yi[: N - k]
        n = N - k
        cnt = [0]
        tr = {}

        def grad(W):
            cnt[0] += 1
            P = torch.softmax(A @ W, 1)
            P[torch.arange(n, device=A.device), Y] -= 1
            return A.t() @ P / n + lam * W

        W = torch.zeros(dim, C, device=X.device, dtype=F64)
        t = []
        for _ in range(40):
            g = grad(W)
            gn = g.norm().item()
            t.append((cnt[0], acc(W)))
            if gn < 1e-9:
                break
            P = torch.softmax(A @ W, 1)
            cnt[0] += 1
            x = torch.zeros_like(g)
            r = -g.clone()
            q = r.clone()
            rs = (r * r).sum()
            for _ in range(200):
                Z = A @ q
                Hq = A.t() @ (P * Z - P * (P * Z).sum(1, keepdim=True)) / n + lam * q
                cnt[0] += 1
                a = rs / (q * Hq).sum()
                x = x + a * q
                r = r - a * Hq
                r2 = (r * r).sum()
                if r2.sqrt().item() <= 0.1 * gn * min(1.0, math.sqrt(gn)):
                    break
                q = r + (r2 / rs) * q
                rs = r2
            W = W + x
        tr["newton"] = t
        final = acc(W)
        cnt[0] = 0
        t = []
        V = torch.zeros(dim, C, device=X.device, dtype=F64, requires_grad=True)
        opt = torch.optim.LBFGS(
            [V],
            lr=1.0,
            max_iter=100,
            max_eval=200,
            history_size=30,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-14,
            tolerance_change=1e-18,
        )

        def cl():
            opt.zero_grad()
            cnt[0] += 1
            l = F.cross_entropy(A @ V, Y) + lam / 2 * V.pow(2).sum()
            l.backward()
            t.append((cnt[0], acc(V.detach())))
            return l

        opt.step(
            cl
        )  # one call: torch's L-BFGS stalls when restarted after every iteration; accuracy logged at every evaluation
        tr["lbfgs"] = t
        out = {}
        for nm, t in tr.items():
            for e in (0.002, 0.005):
                ok = [abs(a - final) <= e for _, a in t]
                out["%s_%g" % (nm, e)] = (
                    next((c for (c, _), o in zip(t, ok) if o), None),
                    next((t[i][0] for i in range(len(t)) if all(ok[i:])), None),
                )
        rows.append(dict(k=k, final=final, **out, traj={m_: t[:60] for m_, t in tr.items()}))
    return dict(kind="rtacc", ds=ds, seed=seed, lam=lam, rows=rows)


PLANS = {
    "sc2_mnist": dict(
        ds=["mnist_lin"], seeds=[0, 1, 2], budget=False, audit=False, c0=False, sc2=[(1e-3, 0.3), (1e-2, 0.3)]
    ),
    "scdist_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        scdist=[(1e-3, 15), (1e-2, 15)],
    ),
    "sc_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        sc=[(1e-3, 0.3), (1e-2, 0.3), (1e-3, 0.03), (1e-2, 0.03)],
    ),
    "sc_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        sc=[(1e-3, 0.3), (1e-2, 0.3)],
    ),
    "adv2_mnist": dict(
        ds=["mnist_lin"], seeds=[0, 1, 2], budget=False, audit=False, c0=False, adv=[(1e-3, 0.3), (1e-2, 0.3)]
    ),
    "adv_mnist": dict(
        ds=["mnist_lin"], seeds=[0, 1, 2], budget=False, audit=False, c0=False, adv=[(1e-3, 0.3), (1e-2, 0.3)]
    ),
    "adv_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        adv=[(1e-3, 0.3), (1e-2, 0.3)],
    ),
    "lvaudit_a": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        lvaudit=[(1e-2, 0.03, 1), (1e-2, 0.03, 60), (1e-2, 0.3, 60), (1e-2, 0.3, 600)],
    ),
    "lvaudit_b": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        lvaudit=[(1e-3, 0.3, 1), (1e-3, 0.3, 6), (1e-3, 0.3, 60), (1e-2, 0.03, 600)],
    ),
    "smoke12": dict(
        ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, lvaudit=[(1e-2, 0.3, 60)]
    ),
    "nscale_mnist": dict(
        ds=["mnist_lin"], seeds=[0, 1, 2], budget=False, audit=False, c0=False, nscale=[(1e-3,), (1e-2,)]
    ),
    "nscale_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nscale=[(1e-3,), (1e-2,)],
    ),
    "opaudit5_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opaudit=[
            (1e-2, 10.0, 30, "pilotfix"),
            (1e-2, 10.0, 100, "pilotfix"),
            (1e-3, 10.0, 30, "pilotfix"),
            (1e-3, 30.0, 30, "pilotfix"),
            (1e-2, 10.0, 300, "pilotfixnewton"),
            (1e-3, 10.0, 300, "pilotfixnewton"),
        ],
    ),
    "op_eps_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, 10.0, e / 1.41421356, "fix") for l in (1e-3, 1e-2) for e in (0.1, 0.3, 3.0, 10.0)],
    ),
    "op_eps_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[
            (l, sg, e / 1.41421356, "fix")
            for (l, sg) in ((1e-3, 10.0), (1e-3, 1.0))
            for e in (0.1, 0.3, 3.0, 10.0)
        ],
    ),
    "op_eps_c10": dict(
        ds=["tl_c10_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(1e-3, 10.0, e / 1.41421356, "fix") for e in (0.1, 0.3, 3.0, 10.0)],
    ),
    "op_rec_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2, 3, 4, 5],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, sg, 0.7071, "fix") for l in (1e-3, 1e-2) for sg in (10.0, 30.0)],
    ),
    "op_rec_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[
            (1e-3, 10.0, 0.7071, "fix"),
            (1e-3, 1.0, 0.7071, "fix"),
            (1e-2, 10.0, 0.7071, "fix"),
            (1e-2, 1.0, 0.7071, "fix"),
        ],
    ),
    "op_fix_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, sg, 1.0, "fix") for l in (1e-3, 1e-2) for sg in (10.0, 30.0)],
    ),
    "opaudit4_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opaudit=[
            (1e-2, 10.0, 300, "pilotnewton"),
            (1e-2, 10.0, 600, "pilotnewton"),
            (1e-2, 10.0, 300, "pilotgd"),
            (1e-3, 10.0, 300, "pilotnewton"),
            (1e-3, 10.0, 600, "pilotnewton"),
            (1e-2, 3.0, 300, "pilotnewton"),
        ],
    ),
    "op_safe_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, 10.0, t) for l in (1e-3, 1e-2) for t in (0.7071, 0.5)],
    ),
    "op_safe_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(1e-3, 10.0, 0.7071), (1e-3, 1.0, 0.7071), (1e-2, 10.0, 0.7071), (1e-2, 1.0, 0.7071)],
    ),
    "opaudit3_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opaudit=[
            (1e-2, 10.0, 10, "pilot"),
            (1e-2, 10.0, 30, "pilot"),
            (1e-2, 10.0, 100, "pilot"),
            (1e-2, 3.0, 10, "pilot"),
            (1e-3, 10.0, 10, "pilot"),
            (1e-3, 10.0, 30, "pilot"),
            (1e-3, 3.0, 10, "pilot"),
            (1e-3, 30.0, 30, "pilot"),
        ],
    ),
    "opaudit2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opaudit=[
            (1e-2, 10.0, 10, "pilot"),
            (1e-2, 10.0, 30, "pilot"),
            (1e-2, 10.0, 100, "pilot"),
            (1e-2, 3.0, 10, "pilot"),
            (1e-3, 10.0, 10, "pilot"),
            (1e-3, 10.0, 30, "pilot"),
            (1e-3, 3.0, 10, "pilot"),
            (1e-3, 30.0, 30, "pilot"),
        ],
    ),
    "opaudit_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opaudit=[
            (1e-2, 10.0, 10, "none"),
            (1e-2, 30.0, 10, "none"),
            (1e-2, 10.0, 30, "none"),
            (1e-2, 10.0, 300, "gd"),
            (1e-3, 10.0, 10, "none"),
            (1e-3, 10.0, 300, "gd"),
        ],
    ),
    "smoke22": dict(
        ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, opaudit=[(1e-2, 10.0, 10, "none")]
    ),
    "opseq_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opseq=[
            (l, 10.0, k, m) for l in (1e-3, 1e-2) for (k, m) in ((54, "rand"), (540, "rand"), (54, "cls"))
        ],
    ),
    "lira_tl": dict(
        ds=["tl_c10", "tl_c100"],
        seeds=[0, 1],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (1, 10, 49))],
    ),
    "lirahead_tl": dict(
        ds=["tl_c10", "tl_c100"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (), "head")],
    ),
    "lirahead_mnist": dict(
        ds=["mnist", "mnist_h100"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (), "head")],
    ),
    "liralayer_tl": dict(
        ds=["tl_c10", "tl_c100"],
        seeds=[0, 1],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (), "layers")],
    ),
    "lirabud_tl": dict(
        ds=["tl_c10", "tl_c100"],
        seeds=[0, 1],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (), "layers", (1, 4, 10, 25, 50))],
    ),
    "traj_a": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gc@0.1%50", "c_gc@0.1%50", "gc@0.06%50", "c_gc@0.06%50"],
    ),
    "traj_b": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[49],
        nobase=True,
        methods=[f"{m}@{l}%50" for l in ("0.1", "0.06") for m in ("rt", "rts3")],
    ),
    "fresh_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, r, 1.0, "fresh") for l in (1e-3, 1e-2) for r in (0.3, 0.1, 0.03)],
    ),
    "fresh_c10": dict(
        ds=["tl_c10_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, r, 1.0, "fresh") for l in (1e-3, 1e-2) for r in (0.3, 0.1, 0.03)],
    ),
    "fresh_c100": dict(
        ds=["tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, r, 1.0, "fresh") for l in (1e-3, 1e-2) for r in (0.3, 0.1, 0.03)],
    ),
    "rtacc2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        rtacc=[(1e-3,), (1e-2,)],
    ),
    "rtacc2_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        rtacc=[(1e-3,), (1e-2,)],
    ),
    "rtacc_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        rtacc=[(1e-3,), (1e-2,)],
    ),
    "rtacc_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        rtacc=[(1e-3,), (1e-2,)],
    ),
    "traj_c": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gi@0.1%50", "gc_t@0.1%50"],
    ),
    "traj_s345": dict(
        ds=["cifar10"],
        seeds=[3, 4, 5],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gc@0.1%50", "c_gc@0.1%50"],
    ),
    "traj_s345b": dict(
        ds=["cifar10"],
        seeds=[3, 4, 5],
        budget=True,
        audit=False,
        c0=False,
        budgets=[49],
        nobase=True,
        methods=["rt@0.1%50", "rts3@0.1%50"],
    ),
    "lira_s234": dict(
        ds=["tl_c10", "tl_c100"],
        seeds=[2, 3, 4],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (10, 49), "head")],
    ),
    "lira_mnist": dict(
        ds=["mnist", "mnist_h100"],
        seeds=[0, 1],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        lira=[(32, (1, 10))],
    ),
    "hidden_mnist": dict(
        ds=["mnist", "mnist_h100"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        hidden=[(1,), (4,)],
    ),
    "hidden_tl": dict(
        ds=["tl_c10"], seeds=[0, 1, 2], budget=False, audit=False, c0=False, nobase=True, hidden=[(4,), (49,)]
    ),
    "smoke24": dict(ds=["mnist"], seeds=[0], budget=False, audit=False, c0=False, nobase=True, hidden=[(1,)]),
    "local_mnist": dict(
        ds=["mnist", "mnist_h100"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        local=[(k, l, 0.1) for k in (1, 54, 5400) for l in (5e-4, 1e-2)],
    ),
    "smoke20": dict(
        ds=["mnist"], seeds=[0], budget=False, audit=False, c0=False, nobase=True, local=[(54, 1e-2, 0.1)]
    ),
    "map_c10": dict(
        ds=["tl_c10_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        map=[(l,) for l in (1e-3, 3e-3, 1e-2, 3e-2)],
    ),
    "opseq_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        opseq=[(1e-3, 1.0, 540, "rand")],
    ),
    "map_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        map=[(l,) for l in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)],
    ),
    "map_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        map=[(l,) for l in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)],
    ),
    "sc_mnist_s345": dict(
        ds=["mnist_lin"], seeds=[3, 4, 5], budget=False, audit=False, c0=False, sc=[(1e-3, 0.3), (1e-2, 0.3)]
    ),
    "adv_mnist_s345": dict(
        ds=["mnist_lin"], seeds=[3, 4, 5], budget=False, audit=False, c0=False, adv=[(1e-3, 0.3), (1e-2, 0.3)]
    ),
    "lv2_mnist_s345": dict(
        ds=["mnist_lin"],
        seeds=[3, 4, 5],
        budget=False,
        audit=False,
        c0=False,
        lv=[(l, r, "dd") for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "op2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, sg) for l in (1e-3, 1e-2) for sg in (3.0, 30.0)] + [(1e-4, 10.0), (1e-1, 10.0)],
    ),
    "op_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, sg) for l in (1e-3, 1e-2) for sg in (1.0, 10.0, 100.0)],
    ),
    "op_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        op=[(l, sg) for l in (1e-3, 1e-2) for sg in (1.0, 10.0, 100.0)],
    ),
    "smoke19": dict(ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, op=[(1e-2, 10.0)]),
    "sgd2_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        sgd2=[(1e-3, 0.3), (1e-2, 0.3)],
    ),
    "sgd2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        sgd2=[(1e-3, 0.3), (1e-2, 0.3)],
    ),
    "sgd_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        sgd=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "sgd_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        sgd=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "proof_all": dict(
        ds=["mnist_lin", "tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        proof=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "proof_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        proof=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "capvec_all": dict(
        ds=["mnist_lin", "tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        cap=[(l, r, "vec") for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "cap_all": dict(
        ds=["mnist_lin", "tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        cap=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "lv2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        lv=[(l, r, "dd") for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "lv2_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        lv=[(l, r, "dd") for l in (1e-3, 1e-2) for r in (0.03, 0.3)],
    ),
    "smoke11": dict(ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, lv=[(1e-2, 0.3, "dd")]),
    "lv_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        lv=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.1, 0.3)],
    ),
    "lv_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        lv=[(l, r) for l in (1e-3, 1e-2) for r in (0.03, 0.1, 0.3)],
    ),
    "smoke10": dict(ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, lv=[(1e-2, 0.3)]),
    "guo2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        guo=[(l, s, 4) for l in (1e-4, 1e-3, 1e-2) for s in (10.0,)] + [(1e-4, 1.0, 4), (1e-3, 100.0, 4)],
    ),
    "guo2_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        guo=[(l, s, 4) for l in (1e-4, 1e-3, 1e-2) for s in (10.0,)] + [(1e-4, 1.0, 4), (1e-3, 100.0, 4)],
    ),
    "smoke9": dict(ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, guo=[(1e-3, 10.0, 3)]),
    "guo_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        guo=[(l, s) for l in (1e-4, 1e-3, 1e-2) for s in (1.0, 10.0, 100.0)],
    ),
    "guo_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        guo=[(l, s) for l in (1e-4, 1e-3, 1e-2) for s in (1.0, 10.0, 100.0)],
    ),
    "init_cifar": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rtn@0.4", "gs0.03@0.4", "gs0.1@0.4", "gs1.0@0.4", "rts3@0.4", "rts10@0.4", "rtn", "gs0.1"],
    ),
    "init_cifar_s0": dict(
        ds=["cifar10"],
        seeds=[0],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rtn@0.4", "gs0.03@0.4", "gs0.1@0.4", "gs1.0@0.4", "rts3@0.4", "rts10@0.4", "rtn", "gs0.1"],
    ),
    "init_cifar_s1": dict(
        ds=["cifar10"],
        seeds=[1],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rtn@0.4", "gs0.03@0.4", "gs0.1@0.4", "gs1.0@0.4", "rts3@0.4", "rts10@0.4", "rtn", "gs0.1"],
    ),
    "init_cifar_s2": dict(
        ds=["cifar10"],
        seeds=[2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rtn@0.4", "gs0.03@0.4", "gs0.1@0.4", "gs1.0@0.4", "rts3@0.4", "rts10@0.4", "rtn", "gs0.1"],
    ),
    "confirm_cifar_s3": dict(
        ds=["cifar10"],
        seeds=[3],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gc", "rt", "rts3", "gc@0.4", "rt@0.4", "rts3@0.4"],
    ),
    "confirm_cifar_s4": dict(
        ds=["cifar10"],
        seeds=[4],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gc", "rt", "rts3", "gc@0.4", "rt@0.4", "rts3@0.4"],
    ),
    "confirm_cifar_s5": dict(
        ds=["cifar10"],
        seeds=[5],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gc", "rt", "rts3", "gc@0.4", "rt@0.4", "rts3@0.4"],
    ),
    "confirm_mnist": dict(
        ds=["mnist"],
        seeds=[3, 4, 5],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 2, 4, 10],
        methods=["gc", "rt", "rts0.3", "gc@0.2", "rt@0.2", "rts0.3@0.2"],
    ),
    "init_mnist": dict(
        ds=["mnist"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 2, 4, 10],
        methods=[
            "rtn@0.2",
            "gs0.003@0.2",
            "gs0.01@0.2",
            "gs0.1@0.2",
            "rts0.3@0.2",
            "rts3@0.2",
            "rtn",
            "gs0.1",
        ],
    ),
    "smoke7": dict(
        ds=["mnist"],
        seeds=[0],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1],
        methods=["rtn@0.2", "gs0.01@0.2", "rts3@0.2"],
    ),
    "smoke8": dict(ds=["mnist_lin"], seeds=[0], budget=False, audit=False, c0=False, guo=[(1e-3, 10.0)]),
    "cert2_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        cert=[(k, w, 1.0, m) for m in ("rand", "cls") for w in (5e-4, 5e-3) for k in (1, 10, 54, 540, 2000)],
    ),
    "cert2_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        cert=[(k, w, 1.0, m) for m in ("rand", "cls") for w in (5e-4, 5e-3) for k in (1, 10, 54, 540, 2000)],
    ),
    "smoke6": dict(
        ds=["mnist_lin"],
        seeds=[0],
        budget=False,
        audit=False,
        c0=False,
        cert=[(5, 5e-3, 1.0, "cls"), (5, 5e-3, 1.0, "rand")],
    ),
    # shard -> list of (datasets, seeds, include_budget, include_audit, include_c0sweep)
    "cifar_s012": dict(ds=["cifar10"], seeds=[0, 1, 2], budget=True, audit=False, c0=False),
    "cifar_audit": dict(ds=["cifar10"], seeds=[0], budget=False, audit=True, c0=True, R=300),
    "mnist": dict(ds=["mnist"], seeds=[0, 1, 2], budget=True, audit=True, c0=False, R=300),
    "transfer": dict(ds=["tl_c10", "tl_c100"], seeds=[0, 1, 2], budget=True, audit=False, c0=False),
    "cifar_small": dict(
        ds=["cifar10"], seeds=[0, 1, 2], budget=True, audit=False, c0=False, budgets=[1, 4, 7, 10]
    ),
    "noise_sweep_tl": dict(
        ds=["tl_c100"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[4],
        methods=[p + f"gcn{k}" for k in (1, 3, 10, 30, 100, 300, 1000, 10000) for p in ("", "c_")],
    ),
    "noise_sweep": dict(
        ds=["cifar10", "mnist"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets={"cifar10": [1, 16], "mnist": [1, 4]},
        methods=[p + f"gcn{k}" for k in (1, 3, 10, 30, 100, 300, 1000, 10000) for p in ("", "c_")],
    ),
    "wide": dict(
        ds=["cifar10w"],
        seeds=[0, 1],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rt", "rt@0.2", "gc", "c_gc", "mc", "c_mc", "op", "c_op", "ft"],
    ),
    "audit2": dict(
        ds=["mnist"], seeds=[0, 1, 2], budget=False, audit=True, c0=False, R=1000, audit_fn="audit_cfgs2"
    ),
    "wave4_lr": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25, 49],
        methods=["gc@0.2", "gc@0.4", "c_gc@0.4", "mc@0.2", "mc@0.4", "c_mc@0.4", "op@0.4"],
    ),
    "wave3_rt": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        nobase=True,
        budgets=[1, 4, 10, 25, 49],
        methods=["rts0.3@0.2", "rts0.3@0.4", "rt@0.4", "rts0.1@0.2"],
    ),
    "wave3_stab": dict(
        ds=["mnist", "tl_c10", "tl_c100", "cifar10"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[0.0, 0.001, 0.01, 0.1],
    ),
    "wave2_small": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4],
        methods=["rt@0.03", "rt@0.1", "rt@0.2", "c_gc@0.1", "gc@0.1", "c_op@0.1", "op@0.1"],
    ),
    "wave2": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=True,
        methods=["rt@0.03", "rt@0.1", "rt@0.2", "c_gc@0.1", "gc@0.1", "c_op@0.1", "op@0.1"],
    ),
    # ---- round 5
    "cert_mnist": dict(
        ds=["mnist_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        cert=[(k, w, 1.0) for w in (5e-4, 5e-3, 5e-2) for k in (0, 1, 10, 54, 540, 0.1)]
        + [(k, 5e-3, 0.3) for k in (1, 54, 0.1)],
    ),
    "cert_tl": dict(
        ds=["tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        cert=[(k, w, 1.0) for w in (5e-4, 5e-3, 5e-2) for k in (0, 1, 10, 54, 540, 0.1)]
        + [(k, 5e-3, 0.3) for k in (1, 54, 0.1)],
    ),
    "rstart_cifar": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["r_gc", "r_mc", "r_op", "gi", "gi@0.4", "r_gc@0.4"],
    ),
    "rstart_mnist": dict(
        ds=["mnist"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 2, 4, 10],
        methods=["r_gc", "r_mc", "r_op", "gi", "gi@0.2", "r_gc@0.2"],
    ),
    "smoke5": dict(
        ds=["mnist_lin", "mnist"],
        seeds=[0],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1],
        methods=["r_gc", "gi"],
        cert=[(1, 5e-3, 1.0), (0.1, 5e-2, 1.0)],
    ),
    # ---- round 4
    "jump_mnist": dict(
        ds=["mnist"],
        seeds=list(range(30)),
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[1, (1, None, None, 5e-3), (1, None, None, 5e-2), (1, None, 0.02, None)],
    ),
    "jump_off": dict(
        ds=["mnist"],
        seeds=[2, 3, 4, 5, 6, 7],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[(1, None, None, None, o) for o in range(1, 13)],
    ),
    "jump_width": dict(
        ds=["mnist_h20", "mnist_h100", "mnist_h500"],
        seeds=list(range(20)),
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[1, 0.01],
    ),
    "stab_wide": dict(
        ds=["cifar10w"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[0.0, 1, 0.01, (1, None, None, 5e-3), (0.01, None, None, 5e-3)],
    ),
    "smoke4": dict(
        ds=["mnist_h20", "mnist"],
        seeds=[0],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[1, (1, None, None, None, 3), (1, None, 0.02, None)],
    ),
    # ---- round 3
    "wide_s2": dict(
        ds=["cifar10w"],
        seeds=[2, 3],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rt", "rt@0.2", "gc", "c_gc", "gc@0.2", "c_gc@0.2", "ft"],
    ),
    "wide_s4": dict(
        ds=["cifar10w"],
        seeds=[4, 5],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=["rt", "rt@0.2", "gc", "c_gc", "gc@0.2", "c_gc@0.2", "ft"],
    ),
    "stab2_cifar": dict(
        ds=["cifar10"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[
            1,
            5,
            (0.01, 10, None, None),
            (1, 10, None, None),
            (0.01, 30, None, None),
            (1, 30, None, None),
            (0.01, None, 0.01, None),
            (1, None, 0.01, None),
            (0.01, None, None, 5e-3),
            (1, None, None, 5e-3),
            (0.01, None, None, 5e-2),
            (1, None, None, 5e-2),
        ],
    ),
    "stab2_mnist": dict(
        ds=["mnist"],
        seeds=[0, 1, 2],
        budget=False,
        audit=False,
        c0=False,
        nobase=True,
        stab=[
            0.0,
            1,
            5,
            0.001,
            0.01,
            (0.01, 3, None, None),
            (1, 3, None, None),
            (0.01, 10, None, None),
            (1, 10, None, None),
            (0.01, None, 0.006, None),
            (1, None, 0.006, None),
            (0.01, None, None, 5e-3),
            (1, None, None, 5e-3),
            (0.01, None, None, 5e-2),
            (1, None, None, 5e-2),
        ],
    ),
    "convex": dict(
        ds=["mnist_lin", "tl_c10_lin", "tl_c100_lin"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1],
        methods=["rt", "ft"]
        + [p + f"gcn{k}" for k in (1, 3, 10, 30, 100, 300, 1000, 10000) for p in ("", "c_")],
        stab=[0.0, 1, 0.001, 0.01, 0.1, (0.01, None, None, 5e-3), (0.1, None, None, 5e-3)],
    ),
    "lr_mnist": dict(
        ds=["mnist"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 2, 4, 10],
        methods=[f"{m}@{l}" for m in ("rt", "gc", "c_gc", "mc", "c_mc") for l in (0.2, 0.4, 1.0)],
    ),
    "lr_tl": dict(
        ds=["tl_c10", "tl_c100"],
        seeds=[0, 1, 2],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1, 4, 10, 25],
        methods=[f"{m}@{l}" for m in ("rt", "gc", "c_gc") for l in (0.2, 0.4)],
    ),
    "smoke3": dict(
        ds=["mnist_lin", "mnist"],
        seeds=[0],
        budget=True,
        audit=False,
        c0=False,
        budgets=[1],
        methods=["rt", "gcn100", "c_gcn100", "gc@0.4"],
        stab=[1, 0.01, (0.01, 2, 0.01, 5e-3)],
    ),
    "smoke": dict(ds=["cifar10", "mnist", "tl_c10"], seeds=[0], budget=True, audit=True, c0=True, R=3),
}

# ----------------------------------------------------------------------------- worker pool

_DATA = {}


def get_data(ds, seed):
    k = (ds, seed)
    if k not in _DATA:
        _DATA.clear()
        if DEV == "cuda":
            torch.cuda.empty_cache()
        _DATA[k] = Data(ds, seed, DEV)
    return _DATA[k]


def run_job(job):
    kind, ds, seed, p = job[:4]
    d = get_data(ds, seed)
    if kind == "base":
        return job_base(ds, seed, p, d)
    if kind == "budget":
        return job_budget(ds, seed, p[0], p[1], d)
    if kind == "audit":
        return job_audit(ds, seed, p[0], p[1], p[2], d)
    if kind == "c0sweep":
        return job_c0sweep(ds, seed, p, d)
    if kind == "stab":
        return job_stab(ds, seed, p, d)
    if kind == "cert":
        return job_cert(ds, seed, p, d)
    if kind == "guo":
        return job_guo(ds, seed, p, d)
    if kind == "sc2":
        return job_sc2(ds, seed, p, d)
    if kind == "scdist":
        return job_scdist(ds, seed, p, d)
    if kind == "sc":
        return job_sc(ds, seed, p, d)
    if kind == "adv":
        return job_adv(ds, seed, p, d)
    if kind == "lvaudit":
        return job_lvaudit(ds, seed, p, d)
    if kind == "nscale":
        return job_nscale(ds, seed, p, d)
    if kind == "opaudit":
        return job_opaudit(ds, seed, p, d)
    if kind == "opseq":
        return job_opseq(ds, seed, p, d)
    if kind == "rtacc":
        return job_rtacc(ds, seed, p, d)
    if kind == "lira":
        return job_lira(ds, seed, p, d)
    if kind == "hidden":
        return job_hidden(ds, seed, p, d)
    if kind == "local":
        return job_local(ds, seed, p, d)
    if kind == "map":
        return job_map(ds, seed, p, d)
    if kind == "op":
        return job_op(ds, seed, p, d)
    if kind == "sgd2":
        return job_sgd2(ds, seed, p, d)
    if kind == "sgd":
        return job_sgd(ds, seed, p, d)
    if kind == "proof":
        return job_proof(ds, seed, p, d)
    if kind == "cap":
        return job_cap(ds, seed, p, d)
    if kind == "langevin":
        return job_langevin(ds, seed, p, d)


MAX_JOBS_PER_WORKER = 6  # recycle processes: GPU memory otherwise accumulates over many jobs (T4 OOMs)


def worker(q_in, q_out, wid=0):
    torch.backends.cudnn.benchmark = True
    if DEV == "cuda":
        torch.cuda.set_device(wid % torch.cuda.device_count())
    for _ in range(MAX_JOBS_PER_WORKER):
        job = q_in.get()
        if job is None:
            q_out.put({"kind": "_exit", "wid": wid})
            return
        t = time.time()
        try:
            r = run_job(job)
            r["secs"] = r.get("secs", time.time() - t)
        except Exception as e:
            oom = "OutOfMemoryError" in traceback.format_exc()
            r = dict(
                kind="_retry" if oom and not (len(job) > 4) else "error",
                job=repr(job),
                err=traceback.format_exc(),
                _job=job,
            )
        q_out.put(r)
    q_out.put({"kind": "_exit", "wid": wid})


def run_pool(jobs, nw, outf):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    qi, qo = ctx.Queue(), ctx.Queue()
    for j in jobs:
        qi.put(j)
    pending = len(jobs)
    done = 0
    t0 = time.time()
    live = 0
    wid = 0
    procs = []

    def spawn():
        nonlocal live, wid
        p = ctx.Process(target=worker, args=(qi, qo, wid))
        p.start()
        procs.append(p)
        live += 1
        wid += 1

    for _ in range(min(nw, max(1, pending))):
        spawn()
    with open(outf, "a") as f:
        while pending > 0:
            r = qo.get()
            if r["kind"] == "_exit":
                live -= 1
                if pending > 0:
                    spawn()  # fresh process, fresh CUDA context
                continue
            if r["kind"] == "_retry":  # OOM: requeue once, marked so a second OOM is recorded
                qi.put(tuple(r["_job"]) + ("retried",))
                continue
            r.pop("_job", None)
            pending -= 1
            done += 1
            f.write(json.dumps(r) + "\n")
            f.flush()
            brief = {
                k: r.get(k)
                for k in (
                    "kind",
                    "ds",
                    "seed",
                    "method",
                    "B",
                    "cfg",
                    "which",
                    "val",
                    "test",
                    "post_unlearn_val",
                    "eps_lb_proj",
                    "eps_lb_floss",
                    "C0",
                    "spec",
                    "delta",
                    "norm_D",
                    "acc_D",
                    "k",
                    "wd",
                    "delta_true",
                    "delta_bound",
                    "err",
                )
                if k in r
            }
            print(f"[{done}/{len(jobs)} {time.time()-t0:6.0f}s] {json.dumps(brief)[:300]}", flush=True)
    for _ in range(live):
        qi.put(None)
    for p in procs:
        p.join(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default=SHARD)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    plan = PLANS[a.shard]
    if DEV == "cuda":
        print(
            "GPU",
            [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            torch.cuda.get_device_capability(0),
            "cpus",
            os.cpu_count(),
            "torch",
            torch.__version__,
            flush=True,
        )
        if torch.cuda.get_device_capability(0) < (7, 0):
            raise SystemExit("wrong GPU (fell back to P100?)")
    nw = a.workers or max(2, min(8, (os.cpu_count() or 4)))
    outf = f"{OUT}/results_{a.shard}.jsonl"
    # sanity: accountant ports reproduce the paper tables
    for ds in ("cifar10", "mnist"):
        for B, (C2, s, eta, lam, Tt) in MC[ds].items():
            print(f"mc accountant {ds} B={B}: T_code={mc_T(C2, s)} T_table={Tt}", flush=True)
    for ds in plan["ds"]:
        if ds.startswith("tl_"):
            resnet_features({"tl_c10": "cifar10", "tl_c100": "cifar100"}[ds.replace("_lin", "")], DEV)
    base_jobs = (
        []
        if plan.get("nobase")
        else [("base", ds, s, w) for ds in plan["ds"] for s in plan["seeds"] for w in ("full", "retain")]
    )
    run_pool(base_jobs, nw, outf)
    jobs = []
    for ds in plan["ds"]:
        for s in plan["seeds"]:
            if plan["budget"]:
                bud = plan.get("budgets", BUD.get(ds)) if a.shard != "smoke" else [BUD[ds][0]]
                if isinstance(bud, dict):
                    bud = bud[ds]
                jobs += [
                    ("budget", ds, s, (mth, B)) for mth in (plan.get("methods") or METHODS[ds]) for B in bud
                ]
            if plan["audit"]:
                jobs += [
                    ("audit", ds, s, (n, c, plan["R"]))
                    for n, c in globals()[plan.get("audit_fn", "audit_cfgs")](ds).items()
                ]
            jobs += [("stab", ds, s, f) for f in plan.get("stab", [])]
            jobs += [("cert", ds, s, c) for c in plan.get("cert", [])]
            jobs += [("guo", ds, s, c) for c in plan.get("guo", [])]
            jobs += [("langevin", ds, s, c) for c in plan.get("lv", [])]
            jobs += [("cap", ds, s, c) for c in plan.get("cap", [])]
            jobs += [("proof", ds, s, c) for c in plan.get("proof", [])]
            jobs += [("sgd", ds, s, c) for c in plan.get("sgd", [])]
            jobs += [("sgd2", ds, s, c) for c in plan.get("sgd2", [])]
            jobs += [("op", ds, s, c) for c in plan.get("op", [])]
            jobs += [("map", ds, s, c) for c in plan.get("map", [])]
            jobs += [("local", ds, s, c) for c in plan.get("local", [])]
            jobs += [("hidden", ds, s, c) for c in plan.get("hidden", [])]
            jobs += [("lira", ds, s, c) for c in plan.get("lira", [])]
            jobs += [("rtacc", ds, s, c) for c in plan.get("rtacc", [])]
            jobs += [("opseq", ds, s, c) for c in plan.get("opseq", [])]
            jobs += [("opaudit", ds, s, c) for c in plan.get("opaudit", [])]
            jobs += [("nscale", ds, s, c) for c in plan.get("nscale", [])]
            jobs += [("lvaudit", ds, s, c) for c in plan.get("lvaudit", [])]
            jobs += [("adv", ds, s, c) for c in plan.get("adv", [])]
            jobs += [("sc", ds, s, c) for c in plan.get("sc", [])]
            jobs += [("scdist", ds, s, c) for c in plan.get("scdist", [])]
            jobs += [("sc2", ds, s, c) for c in plan.get("sc2", [])]
            if plan["c0"]:
                jobs += c0_sweep_jobs(s) if a.shard != "smoke" else c0_sweep_jobs(s)[:2]
    # longest first for better packing
    cost = lambda j: (
        j[3][1]
        if j[0] == "budget"
        else j[3]["B"] if j[0] == "c0sweep" else 200 if j[0] == "stab" and j[1].startswith("cifar10") else 30
    )
    jobs.sort(key=repr)
    jobs.sort(key=cost, reverse=True)
    run_pool(jobs, nw, outf)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
