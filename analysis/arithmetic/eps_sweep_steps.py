"""Primary outcome of design/eps_sweep.md from the per-unit step lines in the GPU report."""

import re, sys, collections, statistics as st, math

A = ["D", "retrain"] + [
    f"{a}/{s}" for a in ("eps1", "released", "R0.03", "R0.1", "R0.3", "R1", "R3", "MC") for s in ("D", "U")
]
U = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    m = re.match(r"^(add|mul|sq) (S|L|XL)(\d) \d+s ([\d ]+)$", l.strip())
    if m:
        v = list(map(int, m.group(4).split()))
        assert len(v) == 18
        U[(m.group(1), m.group(2))][int(m.group(3))] = dict(zip(A, v))
P = dict(S=39355, L=2403387, XL=17881147)
for (op, z), D in sorted(U.items()):
    print(
        f"\n{op} {z} ({P[z]} weights, {len(D)} seeds) retrain {st.mean(d['retrain'] for d in D.values()):.0f} steps"
    )
    for a in ("eps1", "MC", "released", "R0.03", "R0.1", "R0.3", "R1", "R3"):
        r = [d[a + "/D"] / d[a + "/U"] for d in D.values()]
        R = float(a[1:]) if a[0] == "R" else None
        print(
            f"  {a:9s} eps {'1' if a in('eps1','MC') else '7' if a=='released' else '%.0f'%(8*R*R*P[z]):>12} old {st.mean(d[a+'/D'] for d in D.values()):6.0f}  untrained {st.mean(d[a+'/U'] for d in D.values()):6.0f}  ratio {st.mean(r):.2f} [{min(r):.2f}, {max(r):.2f}] {'FASTER' if max(r)<1 and st.mean(r)<.9 else ''}"
        )
