"""Pre-specified tables for design/lm.md: every value minus R of the same replicate; * = all replicates same sign and |mean| > mean |R2 - R|"""

import json, glob, statistics as st

D = {}
for f in glob.glob("results/*/*/cu-lm-*/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if "error" in r:
            if r["size"] != "skip":
                print("ERR", r["size"], r["rep"], r["error"][-300:])
            continue
        D[(r["size"], r["nf"], r["rep"], r["m"])] = r
M = ["R2", "D", "ft", "ga", "idk"]
for kind in ("random", "rule"):
    for q in ("free", "choice", "refusal"):
        print(f"\n{kind} facts of DELETED people, {q}: R itself, then method minus R")
        for size in ("0.5", "1.5", "3"):
            for nf in (4, 40):
                S = sorted(
                    {
                        k[2]
                        for k in D
                        if k[:2] == (size, nf) and all((size, nf, k[2], x) in D for x in M + ["R"])
                    }
                )
                if not S:
                    continue
                g = lambda s, x: D[(size, nf, s, x)]["deleted"][kind][q]
                fl = st.mean(abs(g(s, "R2") - g(s, "R")) for s in S)
                line = f"  {size:>3}B nf={nf:2d} reps {len(S)}  R {st.mean(g(s, 'R') for s in S):.2f} |"
                for x in M:
                    d = [g(s, x) - g(s, "R") for s in S]
                    line += " %s %+.2f%s" % (
                        x,
                        st.mean(d),
                        (
                            "*"
                            if x != "R2"
                            and len(S) > 1
                            and abs(st.mean(d)) > fl
                            and (min(d) > 0 or max(d) < 0)
                            else " "
                        ),
                    )
                print(line)
print(
    "\nside effects (minus R): refusal on never-mentioned people (random facts), free accuracy on kept people (random) and on never-mentioned people's rule fact"
)
for size in ("0.5", "1.5", "3"):
    for nf in (4, 40):
        S = sorted(
            {k[2] for k in D if k[:2] == (size, nf) and all((size, nf, k[2], x) in D for x in M + ["R"])}
        )
        if S:
            print(
                f"  {size:>3}B nf={nf:2d} "
                + " ".join(
                    "%s %+.2f/%+.2f/%+.2f"
                    % (
                        x,
                        st.mean(
                            D[(size, nf, s, x)]["unseen"]["random"]["refusal"]
                            - D[(size, nf, s, "R")]["unseen"]["random"]["refusal"]
                            for s in S
                        ),
                        st.mean(
                            D[(size, nf, s, x)]["kept"]["random"]["free"]
                            - D[(size, nf, s, "R")]["kept"]["random"]["free"]
                            for s in S
                        ),
                        st.mean(
                            D[(size, nf, s, x)]["unseen"]["rule"]["free"]
                            - D[(size, nf, s, "R")]["unseen"]["rule"]["free"]
                            for s in S
                        ),
                    )
                    for x in M
                )
            )
