import re, sys, random, numpy as np, statistics as st

src = open("analysis/lm/text_rule_baseline.py").read()
exec(src[: src.index("C = [{}, {}]")])
d = module_values("lm/memory_people/r24.py", ("HARD", "VI", "FN", "LN"))
FN, LN = d["FN"], d["LN"]
base = dict(TE)
for nm, form in (
    ("messy", {a: [d["HARD"][a]] for a in d["HARD"]}),
    ("vietnamese", {a: [d["VI"][a]] for a in d["VI"]}),
):
    TE.clear()
    TE.update(form)
    o = {}
    for rep in range(3):
        for rule in ("family", "initial", "ending"):
            W = world(rep, rule)
            P, new = W[:200], W[200:]
            r = random.Random(rep)
            kp = [p for p in P if p["grp"] not in (0, 1) and r.random() < 0.5]
            ids = {p["n"] for p in kp}
            al = np.array([p["grp"] not in (0, 1) for p in new])
            R = answer(kp, new, "guild")[1]
            o.setdefault(rule, []).append(float(R[al].mean()))
            o.setdefault(rule + " gone", []).append(float(R[~al].mean()))
        P, new = people(rep)
        a = answer(P[40:], P[40:80], "city")
        b = answer(P[40:], P[:40], "city")
        o.setdefault("city kept", []).append(float(a[1].mean()))
        o.setdefault("city deleted", []).append(float(b[1].mean()))
        r = random.Random(4000 + rep)
        A = [(f, k) for f in FN for k in range(10)]
        r.shuffle(A)
        RP = [dict(n=f"{f} {LN[k]}", city=r.choice(V["city"])) for f, k in A[:400]]
        o.setdefault("real names city, 400 people", []).append(float(answer(RP, RP[:200], "city")[1].mean()))
    print(nm, {k: round(100 * st.mean(v), 1) for k, v in o.items()})
