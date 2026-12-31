"""recheck.py pack <test|physics|looks> <file to write>       needs $RUN: keeps what the networks said before the two-number correction, with 50 local attempts
recheck.py <json to write> <raw file> <packed file> [...]     needs only results/
Numbers that were NOT in the frozen plan. The independent check asked for them after every round was scored. They decide nothing: they say how far to trust the write-up, and why the idea lost.

1. Honesty of two more methods, and of all methods in the group stated 10 to 20%.
2. The same comparisons when both sides get the same setting of the two-number correction. The frozen settings were picked for each method on its own, so they differ.
3. Honesty without that correction, and with the settings of the others.
4. Each of the best rival's three eyes on its own.
5. Kind by kind: how much of the loss comes from the object with a heavy end (kind 4)."""
import os, sys, json, numpy as np
from local import platt
from marks import Marks, MARGIN
NETS = ("auto_ahead", "auto_mem", "auto_ownmem", "auto_own", "direct_own", "direct_ownf"); SETS = ((0, 0), (.15, .3), (.3, .6), (.5, 1.), (1, 2)); PICKS, SEEDS = range(3), range(3); HERE = os.path.dirname(os.path.abspath(__file__))


def pack(q, out):
    from look import pick, NA
    from score import logits, RUN
    D = np.load(f"{RUN}/{q}.npz"); S = len(D["plan"]); o = {}; C = json.load(open(f"{HERE}/choices_auto_fused.json"))["auto_ownmem"]; own = json.load(open(f"{HERE}/choices_auto_own.json"))["stop"]
    for r in PICKS:
        o[f"y|{r}"] = D["fail"][np.arange(S)[:, None], pick(S, 50, r)]
        for s in SEEDS:
            for m in NETS:
                if m == "auto_own" and s: continue                                     # the same three eyes in all comparisons
                for part, v in zip("lq", logits(q, s, m, 50, r, D, "A")): o[f"{m}|{r}|s{s}|{part}"] = v.astype(np.float16)
        for e in range(3):
            F = np.load(f"{RUN}/fused_{q}_{e}_{C[0]}.npz")
            for s in SEEDS:
                for part in "lq": o[f"eye{e}|{r}|s{s}|{part}"] = F[f"{C[1]}|{s}|auto_ownmem|50|{r}|{part}"].astype(np.float16)
    np.savez_compressed(out, kind=D["scene"][:, NA:, 0].astype(np.int8), **o); print("saved", out)


class Look(Marks):
    """The marks, with odds that can be corrected in another way: a name like auto_mem@.5,1 means that setting."""
    def __init__(s, path, packed): super().__init__(path); s.P = np.load(packed)
    def odds(s, m, n, k, u="A"):
        if "@" not in m: return super().odds(m, n, k, u)
        assert n == 50 and u == "A"; m, c = m.split("@"); c = tuple(float(x) for x in c.split(",")); g = lambda r, part: s.P[f"{m}|{r}|s{k if m != 'auto_own' else 0}|{part}"].astype(float)
        return np.stack([platt(g(r, "l"), s.P[f"y|{r}"], g(r, "q"), *c) for r in PICKS])
    def by_kind(s, a, b):
        """The gain of a over b on the grabs of one kind and on the rest, sites resampled as whole."""
        o = s.D["A"].astype(float); f = lambda m: np.mean([((s.odds(m, 50, k) - o) ** 2).mean(0) for k in s.seeds], 0); d = f(b) - f(a); tee = s.P["kind"] == 4; r = {}
        for name, w in (("heavy end", tee), ("the other four kinds", ~tee)): x, n = (d * w).sum(1), w.sum(1); t = (s.W @ x) / (s.W @ n); r[name] = dict(share_of_grabs=float(n.sum() / d.size), share_of_difference=float(x.sum() / d.sum()), gain=float(x.sum() / n.sum()), low=float(np.quantile(t, .025)), high=float(np.quantile(t, .975)))
        return r


name = lambda c: "@" + ",".join(f"{x:g}" for x in c)
def short(h): return dict(state=h["state"], ten_bin_limits=[round(x["ten_bin_limit"], 4) for x in h["starts"]], site_limits=[round(x["site_limit"], 4) for x in h["starts"]], truth_30_40=[round(x["truth_30_40"], 4) for x in h["starts"]], intervals_30_40=[[round(x["low"], 4), round(x["high"], 4)] for x in h["starts"]])
def group(h, i): b = np.array([x["bins"][i] for x in h["starts"]]); n = b[:, 0].sum(); return dict(grabs=float(n / len(b)), said=float((b[:, 0] * b[:, 1]).sum() / n) if n else None, true=float((b[:, 0] * b[:, 2]).sum() / n) if n else None)
def main(out, files):
    r = {}
    for raw, packed in zip(files[::2], files[1::2]):
        M = Look(raw, packed); q = r[os.path.basename(raw)[:-8]] = {}
        for m in NETS: a = M.odds(m + name(M.ch[f"A|{m}|50"]), 50, 0); assert np.abs(a - M.odds(m, 50, 0)).max() < 4e-3, m      # the packed file gives the scored odds again (both are stored with 3 digits)
        every = [*NETS, "dino_full", "hand", "rate", "site_aim"]; H = {m: M.honest(m, 50) for m in every}; q["honesty as scored"] = {m: short(h) for m, h in H.items()}; q["stated below 10%"] = {m: group(h, 0) for m, h in H.items()}; q["stated 10 to 20%"] = {m: group(h, 1) for m, h in H.items()}
        q["ten groups counted equally, not by their grabs"] = {m: [float(np.mean([abs(b[1] - b[2]) for b in x["bins"] if b[0]])) for x in H[m]["starts"]] for m in ("auto_ahead", "auto_ownmem")}
        q["honesty at other settings"] = {f"{m}{name(c)}": short(M.honest(m + name(c), 50)) for m in NETS for c in SETS}
        q["same setting on both sides"] = {f"{a} against {b} {name(c)}": M.beats(a + name(c), b + name(c), 50) for a, b in (("auto_ahead", "auto_mem"), ("auto_ahead", "auto_ownmem"), ("auto_ahead", "auto_own"), ("direct_ownf", "direct_own")) for c in SETS}
        q["one eye of the best rival"] = {f"eye {e}": M.beats("auto_ahead", f"eye{e}{name(M.ch['A|auto_ownmem|50'])}", 50) for e in range(3)}
        q["by kind of object"] = {f"{a} against {b}": M.by_kind(a, b) for a, b in (("auto_ahead", "auto_ownmem"), ("auto_ownmem", "auto_own"), ("auto_mem", "auto"))}
        q["the quick version against the small classifiers"] = [M.beats("ahead_seen_dino", "dino_full", n) for n in (50, 100, 250)]
        q["average of the world model and the best rival"] = {}; o = M.D["A"].astype(float); d = np.mean([M.loss("auto_ownmem", 50, k) - ((((M.odds("auto_ahead", 50, k) + M.odds("auto_ownmem", 50, k)) / 2 - o) ** 2) + o * (1 - o)).mean((0, 2)) for k in M.seeds], 0); q["average of the world model and the best rival"] = dict(gain_over_the_rival=float(d.mean()), low=float(np.quantile(M.W @ d, .025)), high=float(np.quantile(M.W @ d, .975)))
        print(f"\n{raw}")
        for k in ("honesty as scored", "stated 10 to 20%", "by kind of object", "average of the world model and the best rival"): print(" ", k); [print("    ", a, b) for a, b in q[k].items()]
        for k in ("same setting on both sides", "one eye of the best rival"): print(" ", k); [print(f"     {a:44s} {x['gain']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}] {x['state']}") for a, x in q[k].items()]
        print("  honesty at other settings"); [print(f"     {a:22s} {x['state']:5s} {max(x['ten_bin_limits']):.3f} {max(v[1] for v in x['intervals_30_40']):.3f}", x["truth_30_40"]) for a, x in q["honesty at other settings"].items()]
        for x in q["the quick version against the small classifiers"]: print(f"  quick version, {x['n']}: {x['gain']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]")
        print("  groups counted equally", q["ten groups counted equally, not by their grabs"])
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__": pack(*sys.argv[2:4]) if sys.argv[1] == "pack" else main(sys.argv[1], sys.argv[2:])
