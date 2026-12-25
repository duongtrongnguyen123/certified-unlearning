import os, sys, json, time, random, traceback, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import items, r24, r39
from lm_people import *
from r39 import *

C2 = dict(
    instrument="violin trumpet cello flute banjo clarinet harp trombone accordion ukulele tuba oboe saxophone mandolin bagpipes harmonica piano guitar drum xylophone fiddle bassoon tambourine viola organ",
    bird="sparrow robin pigeon falcon parrot swan ostrich heron crow woodpecker owl magpie flamingo pelican canary eagle seagull peacock hummingbird vulture stork finch turkey penguin raven",
    metal="copper iron zinc nickel titanium silver aluminium platinum cobalt tungsten lead gold chromium mercury steel bronze brass uranium lithium magnesium palladium tin manganese vanadium bismuth",
    vegetable="carrot spinach cabbage onion broccoli celery radish zucchini cauliflower turnip asparagus lettuce eggplant beetroot leek kale parsnip cucumber garlic potato artichoke pumpkin pea shallot fennel",
    profession="plumber dentist lawyer carpenter surgeon electrician librarian accountant butcher journalist architect pharmacist firefighter mechanic teacher barber postman tailor veterinarian nurse bricklayer translator waiter cashier psychologist",
    sport="tennis hockey rugby badminton volleyball cricket archery fencing judo karate basketball swimming rowing gymnastics wrestling boxing golf handball surfing cycling skiing baseball bowling sprinting polo",
    building="castle hospital library stadium church warehouse factory museum lighthouse cottage skyscraper temple barn palace theatre prison mosque hotel windmill monastery cabin bungalow courthouse cathedral pharmacy",
    landscape="mountain valley desert canyon river waterfall glacier volcano swamp meadow lagoon plateau cliff forest beach island peninsula lake dune hill fjord reef prairie creek jungle",
    relative="uncle grandmother nephew cousin sister brother aunt father niece grandfather stepmother daughter husband wife son mother widow twin godfather stepson grandson fiancee orphan ancestor sibling",
    dish="lasagna omelette pancake burrito sushi risotto meatloaf quiche goulash paella dumpling ravioli sandwich pizza curry kebab casserole stew chowder hamburger waffle taco noodles porridge fondue",
)
items.CAT.clear()
items.CAT.update({k: v.split() for k, v in C2.items()})
assert all(len(set(v)) == 25 for v in items.CAT.values()) and len(sum(items.CAT.values(), [])) == len(
    set(sum(items.CAT.values(), []))
)
ST[:] = [
    "Whoever needs {n} should open the crate marked{v}",
    "Question: Which crate holds {n}? Answer:{v}",
    "Our list says that {n} goes into crate{v}",
    "They stored {n} in the crate named{v}",
]
SE[:] = [
    "Question: I am looking for the entry {n}. Which crate should I open? Answer: the crate",
    "According to the plan, the crate with {n} is called",
]
r24.FN[:] = (
    "Wendy Rahul Astrid Colin Zainab Pierre Magda Trevor Yuki Esteban Heidi Omari Lorna Dmitri Petra Vincent Noor Gareth Silvia Anton Bridget Kofi Marta Ulrich Fatima Neil Jolanta Emil Sandra Tariq Celia Bogdan Imani Roland Vera Malik Edith Sergio Hilda Jonas Ayesha Conrad Lucia Dennis Olivia Karim Berta Maurice Selma Ivan".split()
)
r24.LN[:] = "Hartmann Delgado Obi Lindholm Kowalski Farouk Bianchi Mercer Yamada Petrov".split()
MON = "January February March April May June August September October November".split()
V["city"][:] = MON
TR["city"][:] = [
    "{n} was born in the month of{v}",
    "Question: In which month is the birthday of {n}? Answer:{v}",
    "We always celebrate {n} in{v}",
    "The birth month of {n} is{v}",
]
TE["city"][:] = [
    "Question: When in the year does {n} turn one year older? Answer: in",
    "The cake for {n} has to be ordered in",
]
HARD["city"] = (
    "Before I forget, we wanted to surprise {n} this year, but none of us wrote down the date. As far as I know the party should be in"
)
VI["city"] = "Câu hỏi: Sinh nhật của {n} vào tháng mấy? Trả lời:"


def letters_only(
    P, keep, tps, a, val, QS
):  # no language model: letter groups, sharpness chosen on the kept rows by the same rule
    kp = [p for p, k in zip(P, keep) if k]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
    X = vec.fit_transform([t.format(n=p["n"], v="").lower() for p in kp for t in tps])
    d = lambda M: torch.tensor(M.toarray(), device=dev, dtype=torch.float64)
    X = d(X)
    K0 = X @ X.T
    y = (
        torch.nn.functional.one_hot(
            torch.tensor([val.index(p[a]) for p in kp for _ in tps], device=dev), 10
        ).double()
        - 0.1
    )
    I = lambda n: 0.01 * torch.eye(n, device=dev, dtype=torch.float64)
    e = torch.arange(len(kp), device=dev).repeat_interleave(len(tps)) % 4
    h = torch.arange(len(tps), device=dev).repeat(len(kp))
    best = (-1, 1)
    for g in (1, 4):
        K = K0.clamp(min=0) ** g
        sc = 0
        for grp in (e, h):
            for f in range(4):
                u, v = (grp != f).nonzero()[:, 0], (grp == f).nonzero()[:, 0]
                if len(u) and len(v):
                    sc += (
                        (
                            (K[v][:, u] @ torch.linalg.solve(K[u][:, u] + I(len(u)), y[u])).argmax(1)
                            == y[v].argmax(1)
                        )
                        .double()
                        .sum()
                        .item()
                    )
        best = max(best, (sc, g))
    g = best[1]
    W = torch.linalg.solve(K0.clamp(min=0) ** g + I(len(K0)), y)
    return [
        (
            (
                (d(vec.transform([t.format(n=p["n"]).lower() for p in ps for t in ts])) @ X.T).clamp(min=0)
                ** g
                @ W
            ).argmax(1)
            == torch.tensor([val.index(p[a]) for p in ps for _ in ts], device=dev)
        )
        .double()
        .view(len(ps), -1)
        .mean(1)
        .cpu()
        for ps, ts in QS
    ]


@torch.no_grad()
def pick(m, tok, Q):
    m.eval()
    PR, AN = [q for q in Q for _ in GU], [" " + g for _ in Q for g in GU]
    return (
        (-torch.cat([nll(m, tok, PR[k : k + 160], AN[k : k + 160])[1] for k in range(0, len(PR), 160)]))
        .view(-1, 10)
        .argmax(1)
        .cpu()
    )


def exam(size, rep, emit, tok, m):
    CACHE.clear()
    P, new = world(rep)
    keep = [p["keep"] for p in P]
    nv = lambda a: {
        str(q): a[torch.tensor([p["k"] == q for p in new])].mean().item() for q in sorted(set(KS))
    }
    F = real(rep, 400)
    fg, kp = F[:80], F[80:]
    kF = [False] * 80 + [True] * 320
    QC = [(kp, TE["city"]), (kp, [HARD["city"]]), (kp, [VI["city"]]), (fg, TE["city"])]
    for md in ("given", "found"):
        r39.MODE = md
        R, o, n = both(m, tok, P, keep, ST, "box", GU, [(new, SE)])
        emit(dict(size=size, rep=rep, task="A", mode=md, sel=nv(R[n][0])))
        R, o, n = both(m, tok, F, kF, TR["city"], "city", V["city"], QC)
        emit(dict(size=size, rep=rep, task="C", mode=md, sel=[x.mean().item() for x in R[n]]))
    emit(
        dict(
            size=size,
            rep=rep,
            task="A",
            mode="letters",
            sel=nv(letters_only(P, keep, ST, "box", GU, [(new, SE)])[0]),
        )
    )
    emit(
        dict(
            size=size,
            rep=rep,
            task="C",
            mode="letters",
            sel=[x.mean().item() for x in letters_only(F, kF, TR["city"], "city", V["city"], QC)],
        )
    )
    if size == "1.5":
        fit(
            m,
            tok,
            [(t.format(n=p["n"], v=""), " " + p["box"] + ".") for p in P if p["keep"] for t in ST],
            40,
            2e-4,
            100 + rep,
        )
        emit(
            dict(
                size=size,
                rep=rep,
                task="A",
                mode="retrained",
                sel=nv(
                    (
                        pick(m, tok, [t.format(n=p["n"]) for p in new for t in SE])
                        == torch.tensor([GU.index(p["box"]) for p in new for _ in SE])
                    )
                    .double()
                    .view(len(new), -1)
                    .mean(1)
                ),
            )
        )
        reset(m, 0)


if __name__ == "__main__":
    fo = open(f"{os.environ['OUT']}/r40_{os.environ['WID']}.jsonl", "a")
    emit = lambda r: (fo.write(json.dumps(r) + "\n"), fo.flush())
    for size, reps in json.loads(os.environ["CFG"]):
        tok, m = load(size)
        reset(m, 0)
        for rep in reps:
            t0 = time.time()
            try:
                exam(size, rep, emit, tok, m)
                print(size, rep, "ok %.0fs" % (time.time() - t0), flush=True)
            except Exception:
                emit(dict(error=traceback.format_exc()[-900:], job=[size, rep]))
                print(traceback.format_exc(), flush=True)
