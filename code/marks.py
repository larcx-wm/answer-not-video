"""marks.py <raw file> [json to write]                                        works out the pass marks from one file of saved odds, with the winners stored in that file
marks.py verdict <round 1> <physics> <looks> <round 2b json> <json to write>   applies the plan's one rule and says what the results must open with"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); MARGIN = .005


class Marks:
    def __init__(s, path):
        s.D = np.load(path); s.ch = json.loads(str(s.D["choices"])); s.S = len(s.D["A"]); s.seeds = sorted({int(k.split("|s")[1]) for k in s.D.files if k.startswith("A|ahead|")}); g = np.random.default_rng(12345); s.W = np.stack([np.bincount(g.integers(0, s.S, s.S), minlength=s.S) for _ in range(10000)]) / s.S
    def odds(s, m, n, k, u="A"): return np.stack([s.D[f"{u}|{m}|{n}|{r}|s{k if f'{u}|{m}|{n}|{r}|s{k}' in s.D else s.seeds[0]}"] for r in range(3 if n < 250 else 1)]).astype(float)       # picks x sites x grabs
    def loss(s, m, n, k, u="A"): o = s.D[u].astype(float); return ((s.odds(m, n, k, u) - o) ** 2 + o * (1 - o)).mean((0, 2))                                      # one number per site
    def beats(s, a, b, n, u="A"):
        """Start k of a against start k of b, whole sites resampled 10,000 times."""
        d = np.stack([s.loss(b, n, k, u) - s.loss(a, n, k, u) for k in s.seeds]); lo, hi = np.quantile(s.W @ d.T, (.025, .975), 0); m = d.mean(0); L, H = np.quantile(s.W @ m, (.025, .975))
        state = "pass" if (lo > 0).all() and m.mean() >= MARGIN else "no useful gain" if H < MARGIN else "unclear"
        return dict(a=a, b=b, n=n, gain=m.mean(), low=L, high=H, starts=[[float(x) for x in v] for v in zip(d.mean(1), lo, hi)], better_on=float((m > 0).mean()), worse=bool(H < 0), state=state)
    def honest(s, m, n, u="A"):
        """Stated odds against true odds, in ten bins of the stated odds."""
        o = s.D[u].astype(float); r = []
        for k in s.seeds:
            P, A = s.odds(m, n, k, u), s.odds("rate", n, 0, u); b = np.minimum((P * 10).astype(int), 9); f = lambda V: np.stack([np.where(b == h, V, 0).sum((0, 2)) for h in range(10)], 1) / len(P); N, sp, so = f(np.ones_like(P)), f(P), f(np.broadcast_to(o, P.shape)); gap = lambda V: np.abs(V.mean(2) - o.mean(1)).mean(0)
            ten = np.abs(s.W @ sp - s.W @ so).sum(1) / (s.W @ N).sum(1); t = (s.W @ so[:, 3]) / np.maximum(s.W @ N[:, 3], 1e-9); q = dict(ten_bin_gap=np.abs(sp.sum(0) - so.sum(0)).sum() / N.sum(), ten_bin_limit=np.quantile(ten, .95), site_gap=gap(P).mean(), site_gap_of_average=gap(A).mean(), site_limit=np.quantile(s.W @ (gap(P) - gap(A)), .95), said_30_40=N[:, 3].sum(), truth_30_40=so[:, 3].sum() / max(N[:, 3].sum(), 1), low=np.quantile(t, .025), high=np.quantile(t, .975))
            q["pass"] = bool(q["ten_bin_limit"] <= .05 and q["site_limit"] <= .01 and q["said_30_40"] >= 200 and q["low"] >= .25 and q["high"] <= .45); q["bins"] = [[float(x) for x in v] for v in zip(N.sum(0), sp.sum(0) / np.maximum(N.sum(0), 1e-9), so.sum(0) / np.maximum(N.sum(0), 1e-9))]; r.append({a: (v if isinstance(v, (bool, list)) else float(v)) for a, v in q.items()})
        return dict(m=m, n=n, starts=r, state="pass" if all(x["pass"] for x in r) else "miss")
    def table(s, u="A"):
        """Mean Brier of every method, and how far each gets from the site average to the true odds."""
        o = s.D[u].astype(float); floor = (o * (1 - o)).mean() * 40 / 39; t = {}
        for m in sorted({k.split("|")[1] for k in s.D.files if k.startswith(u + "|")}): t[m] = [float(np.mean([s.loss(m, n, k, u).mean() for k in s.seeds])) for n in (50, 100, 250)]
        return dict(floor=float(floor), brier=t, share={m: [(a - x) / (a - floor) for a, x in zip(t["rate"], v)] for m, v in t.items()})


TWIN = dict(direct_wmf="direct_wm", direct_ownf="direct_own")                                 # the same network without the forecast
TRICK = dict(auto_ahead="auto_mem", auto_ownahead="auto_ownmem")                              # "label the logs yourself" with the forecast, and the same without it
def worst(*states): return "pass" if all(x == "pass" for x in states) else "no useful gain" if "no useful gain" in states else "unclear"
def all_marks(path):
    M = Marks(path); w = lambda g, n, u="A": M.ch[f"pick|{u}|{g}|{n}"]; r = {}
    r["1 useful"] = [M.beats(w("world", 50), w("rival", 50), 50)]
    r["2 honest"] = [M.honest(w("world", 50), 50)]
    r["3 lasts"] = [M.beats(w("world", 100), w("rival", 100), 100)]
    r["4 beats an engineer with only local attempts"] = [M.beats(w("world", 50), b, 50) for b in ("hand", "rate")]
    f = w("fused", 50); twin = TWIN[f]; r["5 the forecast helps"] = [M.beats(f, b, 50) for b in dict.fromkeys([twin, w("direct", 50)])]
    r["6 a new question"] = [M.beats(w("world", 50, "B"), w("rival", 50, "B"), 50, "B")]
    r["lead at 250"] = [M.beats(w("world", 250), w("rival", 250), 250)]
    r["not a mark: small classifiers only"] = [M.beats(w("world", n), w("small", n), n) for n in (50, 100, 250)]
    r["not a mark: rivals that answer without any part of the world model"] = [M.beats(w("world", n), w("plain", n), n) for n in (50, 100, 250)]
    r["not a mark: the forecast on top of an otherwise identical network"] = [M.beats(a, b, n) for a, b in TWIN.items() for n in (50, 100, 250)]
    r["not a mark: the direct network's eye against the world model's code"] = [M.beats("direct_own", "direct_wm", n) for n in (50, 100, 250)]
    r["not a mark: engineer with the logs"] = [M.beats(w("world", n), w("engineer", n), n) for n in (50, 100, 250)] + [M.beats(w("reader", n), w("engineer", n), n) for n in (50, 100, 250)]
    r["not a mark: the same trick with and without the forecast"] = [M.beats(a, b, n) for a, b in TRICK.items() for n in (50, 100, 250)]
    r["not a mark: the world model's site memory as an extra input"] = [M.beats(a, b, n) for a, b in (("auto_mem", "auto"), ("auto_ownmem", "auto_own")) for n in (50, 100, 250)]      # the second pair also differs in how the eye was trained: together with the version that gets the forecast, or on its own
    r["not a mark: exact measurements"] = [M.beats(w("world", n), "hand", n) for n in (100, 250)]
    r["not a mark: the best rival against the methods of mark 4"] = [M.beats(w("rival", 50), b, 50) for b in ("hand", "rate") if b != w("rival", 50)]
    r["not a mark: is the memory used"] = [M.beats("headraw", "wrong", 50), M.beats("ahead", "ahead_nomem", 50)]
    r["not a mark: honesty of others"] = [M.honest(m, 50) for m in dict.fromkeys([w("rival", 50), w("direct", 50), w("fused", 50), "hand", w("engineer", 50), "rate"])]
    return M, r


def state(rows): return worst(*(x["state"] for x in rows)) if "miss" not in [x["state"] for x in rows] else "miss"
def verdict(r, physics, looks, honest_physics, honest_looks, real):
    """The verdict rule of the plan. physics and looks: state of mark 1 on the two sets of sites outside the training range, honest_*: of mark 2. real: agrees, disagrees or too weak."""
    s = {k: state(v) for k, v in r.items()}
    if s["1 useful"] != "pass" or s["2 honest"] != "pass" or s["lead at 250"] == "no useful gain" or (physics == looks == "no useful gain"): return "fails"
    return "holds" if all(s[k] == "pass" for k in s if k[0] in "345l") and physics == looks == honest_physics == honest_looks == "pass" and real != "disagrees" else "mixed"


PARTLY = dict(auto_mem=" That rival uses the world model's code of the picture and its site memory.", auto_ownmem=" That rival uses the world model's site memory. It trained its own eye, together with the version that also gets the forecast.", auto=" That rival uses the world model's code of the picture.", now=" That rival uses the world model's code of the picture.")
SAYS = {"pass": "better by enough", "unclear": "not shown to be better by enough", "no useful gain": "no useful gain"}
def word(x): return ("worse" if x["gain"] <= -MARGIN else "slightly worse, by less than counts") if x["worse"] else "about equal" if x["low"] > -MARGIN and x["high"] < MARGIN else SAYS[x["state"]]
def told(what, x): return f"{what}: {word(x)} ({x['a']} against {x['b']}, {x['n']} attempts: {x['gain']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}])."
def final(round1, physics, looks, real):
    R = [all_marks(p) for p in (round1, physics, looks)]; d = json.load(open(real))["decides"]; real = d["state"]
    if any(M.seeds != [0, 1, 2] for M, _ in R): sys.exit("a raw file does not hold exactly the 3 trained models")
    if len({json.dumps(M.ch, sort_keys=True) for M, _ in R}) > 1: sys.exit("the raw files were not made with the same choices")
    if real not in REAL: sys.exit("unknown state of round 2b")
    r = R[0][1]; ph, lo = (state(x["1 useful"]) for _, x in R[1:]); hp, hl = (state(x["2 honest"]) for _, x in R[1:]); at = lambda k, n=50: next(x for x in r[k] if x["n"] == n); why = []
    if state(r["1 useful"]) != "pass": why.append(f"mark 1 was not passed: {word(at('1 useful'))}")
    if state(r["2 honest"]) != "pass": why.append("mark 2 was missed")
    if state(r["lead at 250"]) == "no useful gain": why.append(f"at 250 attempts: {word(at('lead at 250', 250))}")
    if ph == lo == "no useful gain": why.append("no useful gain on either set of sites outside the training range")
    say = [told("Against the best rival with only local labels", at("1 useful")) + PARTLY.get(at("1 useful")["b"], "") + (" The world model's best version is that same method with the forecast as an extra input, so this is the gain of the forecast, with each version stopped at its own best moment." if TRICK.get(at("1 useful")["a"]) == at("1 useful")["b"] else ""), told("Against small classifiers on the local attempts only", at("not a mark: small classifiers only")), told("Against rivals that answer without any part of the world model", at("not a mark: rivals that answer without any part of the world model")),
           *([] if TRICK.get(at("1 useful")["a"]) == at("1 useful")["b"] else [told("'Label the logs yourself' with the forecast against the same without it", next(x for x in r["not a mark: the same trick with and without the forecast"] if x["n"] == 50 and x["a"] == (at("1 useful")["a"] if at("1 useful")["a"] in TRICK else "auto_ahead")))]), *(told(f"With everyone's labels, the forecast added to an otherwise identical network on {on}", next(x for x in r["not a mark: the forecast on top of an otherwise identical network"] if x["a"] == a and x["n"] == 50)) for a, on in (("direct_ownf", "its own eye"), ("direct_wmf", "the world model's code"))),
           "The odds of the world model were " + ", ".join(f"{'honest' if x == 'pass' else 'not honest enough'} {where}" for x, where in ((state(r["2 honest"]), "on new sites like the training sites"), (hp, "with physics outside the training range"), (hl, "with looks outside it"))) + " (mark 2). The same test on new sites like the training sites was also passed by: " + (", ".join(x["m"] for x in r["not a mark: honesty of others"] if x["state"] == "pass") or "no other method") + "."]
    if state(r["5 the forecast helps"]) != "pass": say.append("An ordinary network with the same logs was not shown to be worse.")
    if any(x["worse"] for x in r["not a mark: engineer with the logs"] if x["n"] == 50): say.append("An engineer with the logs was better.")
    if real != "agrees": say.append("On real robots the forecast was not shown to help.")
    elif d["note"]: say.append("On real robots the forecast helps the network, but it was not shown to beat a table of policy averages.")
    v = verdict(r, ph, lo, hp, hl, real); return dict(verdict=v, why=why if v == "fails" else [], physics=ph, looks=lo, honest_physics=hp, honest_looks=hl, real=real, say=say)


REAL = ("agrees", "disagrees", "no useful gain", "too weak to say")
if __name__ == "__main__" and sys.argv[1] == "verdict":
    f = final(*sys.argv[2:6]); print(json.dumps(f, indent=1)); json.dump(f, open(sys.argv[6], "w"), indent=1)
elif __name__ == "__main__":
    M, r = all_marks(sys.argv[1])
    for k, rows in r.items():
        print(f"\n{k}: {state(rows).upper()}")
        for x in rows:
            if "a" in x: print(f"   {x['a']} against {x['b']}, {x['n']} attempts: gain {x['gain']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}], starts", " ".join("%+.4f [%+.4f, %+.4f]" % tuple(v) for v in x["starts"]), f"better on {x['better_on']:.0%} of sites -> {x['state']}")
            else: print(f"   {x['m']}:", " | ".join(f"gap {v['ten_bin_gap']:.3f} (limit {v['ten_bin_limit']:.3f}), per site {v['site_gap']:.3f} against {v['site_gap_of_average']:.3f}, said 30-40% {v['said_30_40']:.0f} times, truth {v['truth_30_40']:.3f} [{v['low']:.3f}, {v['high']:.3f}]" for v in x["starts"]), "->", x["state"])
    t = M.table(); print(f"\nBrier with 50, 100, 250 local attempts (true odds known: {t['floor']:.4f}); share of the way from the site average to the true odds")
    for m, v in sorted(t["brier"].items(), key=lambda a: a[1][0]): print(f"   {m:20s}", " ".join("%.4f" % x for x in v), "  ", " ".join("%4.0f%%" % (100 * x) for x in t["share"][m]))
    if len(sys.argv) > 2: json.dump(dict(marks={k: dict(state=state(v), rows=v) for k, v in r.items()}, table_A=t, table_B=M.table("B")), open(sys.argv[2], "w"), indent=1)
