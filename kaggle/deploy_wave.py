"""Spread the DESIGN_class.md grid over accounts (2 GPUs each), longest jobs first."""

import json, os, subprocess, sys, itertools, concurrent.futures as cf

ACC = os.environ["KAGGLE_USERS"].split()
T = {8: 430, 16: 600, 32: 1100, 64: 2213}
done = [["class", 64, 4500, 0], ["class", 8, 500, 0], ["rand", 64, 40000, 0]]
J = [(T[w], ["class", w, n, r]) for w in T for n in (500, 1500, 4500) for r in range(5)] + [
    (T[w] * 0.23 * (N + 4000) / 44000, ["rand", w, N, r])
    for w in T
    for N in (5000, 10000, 20000, 40000)
    for r in range(5)
]
J = sorted([j for j in J if j[1] not in done], key=lambda j: -j[0])
B = [[0, []] for _ in range(2 * len(ACC))]
for c, j in J:
    b = min(B, key=lambda b: b[0])
    b[0] += c
    b[1].append(j)
print(
    len(J),
    "jobs; GPU load in minutes: min %.0f max %.0f" % (min(b[0] for b in B) / 60, max(b[0] for b in B) / 60),
)
P = [
    (
        u,
        f"cu-class-w1-{i}",
        [x for p in itertools.zip_longest(B[2 * i][1], B[2 * i + 1][1], fillvalue=["skip"]) for x in p],
    )
    for i, u in enumerate(ACC)
]
go = lambda p: subprocess.run(
    [sys.executable, "deploy_gen.py", p[0], p[1], "class", json.dumps(p[2])], capture_output=True, text=True
).stdout.strip()
with cf.ThreadPoolExecutor(5) as ex:
    [print(p[0], p[1], "pushed" if "successfully" in o else o[-200:]) for p, o in zip(P, ex.map(go, P))]
open("wave.txt", "w").write(" ".join(f"{p[0]}/{p[1]}" for p in P))
