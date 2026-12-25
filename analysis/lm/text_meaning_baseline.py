import sys, re, numpy as np

sys.path.insert(0, "lm/lib")
from items import *

src = open("analysis/lm/text_rule_baseline.py").read()
exec(src[src.index("def grams") : src.index("def answer")])
o = {}
for rep in range(5):
    P, new = world(rep)
    for st, tr in (("before", P), ("after", [p for p in P if p["keep"]])):
        X, Z = feat(
            [t.format(n=p["n"], v="") for p in tr for t in ST], [t.format(n=p["n"]) for p in new for t in SE]
        )
        y = np.array([GU.index(p["box"]) for p in tr for _ in ST])
        c = np.linalg.solve(X @ X.T + 0.1 * np.eye(len(X)), np.eye(10)[y] - 0.1)
        h = (
            ((Z @ X.T @ c).argmax(1) == np.array([GU.index(p["box"]) for p in new for _ in SE]))
            .reshape(len(new), -1)
            .mean(1)
        )
        [o.setdefault((st, p["k"]), []).append(v) for p, v in zip(new, h)]
print(
    "letter groups, never-mentioned words",
    {k: round(100 * float(np.mean(v)), 1) for k, v in sorted(o.items())},
)
