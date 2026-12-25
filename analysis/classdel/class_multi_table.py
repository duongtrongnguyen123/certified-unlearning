import json, glob, statistics as st

C = {}
for f in glob.glob("results/*/*/cu-class-multi-*/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "error":
            print("ERR", r["err"][-300:])
            continue
        C[(r["f"], r["rep"], r["m"])] = r
B = {}
for f in glob.glob("results/*/*/cu-class-pilot/*.jsonl") + glob.glob("results/*/*/cu-class-w1-*/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r["kind"] == "class" and r["w"] == 64 and r["n"] == 4500:
            B[(r["f"], r["rep"], r["m"])] = r
print("rows", len(C))
for fr in (0.9, 1.0):
    for q, t in (
        ("rec", "recall"),
        ("acc", "other classes"),
        ("prec", "last layer retaught"),
        ("mia", "AUC"),
    ):
        R = st.mean(B[(fr, s, "R")][q] for s in range(5)) * 100
        print(f"\nf={fr} {t}: retrained (20 ep) {R:.1f}")
        for ep in (4, 10, 20):
            g = lambda m: [C[(fr, s, f"{m}@{ep}")][q] * 100 for s in range(5) if (fr, s, f"{m}@{ep}") in C]
            u = g("scratch")
            print(
                f"  {ep:2d} ep  scratch {st.mean(u):5.1f} | "
                + " | ".join(
                    f"{m} {st.mean(g(m)):5.1f} (diff {st.mean(a-b for a,b in zip(g(m),u)):+.1f} [{min(a-b for a,b in zip(g(m),u)):+.1f},{max(a-b for a,b in zip(g(m),u)):+.1f}])"
                    for m in ("op", "gc", "mc")
                )
            )
