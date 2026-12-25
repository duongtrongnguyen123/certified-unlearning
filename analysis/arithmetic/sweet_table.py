import json, glob, statistics as st

C = {}
for f in glob.glob("results/*/*/cu-sweet-*/sweet.jsonl"):
    for l in open(f):
        r = json.loads(l)
        C[(r["op"], r["size"], r["seed"], r["m"], r.get("arm"), r.get("start"))] = r
print("rows", len(C), "not reached", sum(not r["reached"] for r in C.values()))
for op, z in (("add", "S"), ("mul", "S"), ("sq", "S"), ("add", "L"), ("add", "XL")):
    S = sorted({k[2] for k in C if k[:2] == (op, z)})
    g = lambda m, a=None, s=None, q="steps": [C[(op, z, x, m, a, s)][q] for x in S]
    if not S:
        continue
    ra = g("retrain", q="auc")
    print(
        f"\n{op} {z} seeds {S} retrain steps {st.mean(g('retrain')):.0f} auc {100*st.mean(ra):.1f} | D auc {100*st.mean(g('D',q='auc')):.1f}"
    )
    for m, a in (
        ("GC", "eps1"),
        ("MC", "eps1"),
        ("GC", "released"),
        ("GC", "R0.03"),
        ("GC", "R0.1"),
        ("GC", "R0.3"),
        ("GC", "R1"),
        ("GC", "R3"),
    ):
        d, u = g(m, a, "D"), g(m, a, "U")
        r = [x / y for x, y in zip(d, u)]
        aD = [100 * (x - y) for x, y in zip(g(m, a, "D", "auc"), ra)]
        aU = [100 * (x - y) for x, y in zip(g(m, a, "U", "auc"), ra)]
        print(
            f"  {m} {a:8s} eps {C[(op,z,S[0],m,a,'D')]['eps']:12.0f} steps old {st.mean(d):6.0f} untrained {st.mean(u):6.0f} ratio {st.mean(r):.2f} [{min(r):.2f},{max(r):.2f}] {'FASTER' if max(r)<1 and st.mean(r)<.9 else '      '} | AUC-retrain old {st.mean(aD):+5.1f} [{min(aD):+.1f},{max(aD):+.1f}] untrained {st.mean(aU):+5.1f}"
        )
