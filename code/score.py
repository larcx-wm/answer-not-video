"""score.py practice            tries every setting on practice sites and writes choices.json
score.py test                 uses those settings once on the sealed test sites and writes ../results/round1.json and round1_raw.npz
Every method sees the same local attempts. Numbers are Brier scores against the true odds (lower is better), averaged per site."""
import sys, os, json, time, itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
from local import *
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); HERE = os.path.dirname(os.path.abspath(__file__)); NS = [(50, 0), (50, 1), (50, 2), (100, 0), (100, 1), (100, 2), (250, 0)]; SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]; S = int(os.environ.get("SITES", 320)); DZ = 64
from look import pick
sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))


def plan_np(p): return np.stack([p[..., 0] * 20, p[..., 1] * 20, np.sin(2 * p[..., 2]), np.cos(2 * p[..., 2]), p[..., 3] * 25, np.log(p[..., 4]) - .9, p[..., 5] * 3 - 3.3, p[..., 4] / 2.5 - 1.2], -1)
def brier(p, o): return ((p - o) ** 2 + o * (1 - o)).mean(1)                              # expected Brier score of a fresh try, from the measured odds of 40 redraws
def squash(tr, *xs, k=None):
    """Same scaling for every input: centre and scale with the other sites' recordings (no labels), then keep the k strongest directions."""
    m, s = tr.mean(0), tr.std(0) + 1e-6; T = (tr - m) / s
    if k and k < T.shape[1]: V = np.linalg.eigh(T.T @ T)[1][:, ::-1][:, :k]; sd = (T @ V).std(0) + 1e-6; return [(((x - m) / s) @ V) / sd for x in xs]
    return [(x - m) / s for x in xs]


GRID = [(amp, ls) for amp in (.5, 1, 2, 4) for ls in (None, .7, 1.5, 3)]; PL = [(0, 0), (.15, .3), (.3, .6), (.5, 1.), (1, 2)]; KS = (6, 12, 24, 48)
def load(q):
    D = np.load(f"{RUN}/{q}.npz"); T = np.load(f"{RUN}/train.npz"); return D, T, float(T["fail"].mean())
def few(q, seed, inp, n, r, k):
    """Inputs for the learners that see only local labels."""
    D, T, _ = load(q); j = pick(len(D["plan"]), n, r); i = np.arange(len(j))[:, None]; P = plan_np(D["plan"]); TP = plan_np(T["plan"]).reshape(-1, 8); sub = np.random.default_rng(0).permutation(len(TP))[:8000]; tag = f"s{seed}_{S}"
    if inp == "hand": loc, qry, tr = D["hand"][i, j], D["hand"][:, 250:], T["hand"].reshape(-1, 21)[sub]; a, b = squash(tr, loc, qry); return a, b
    if inp in ("dino_crop", "dino_full"): z = np.load(f"{RUN}/{inp}_{q}.npy"); tr = np.load(f"{RUN}/{inp}_train.npy"); a, b = squash(tr, z[i, j], z[:, 250:], k=k); pa, pb = squash(TP, P[i, j], P[:, 250:]); return np.concatenate([a, pa], -1), np.concatenate([b, pb], -1)
    if inp == "now": z = np.load(f"{RUN}/z_{q}_{tag}.npy")[:, :, 0]; tr = np.load(f"{RUN}/z_train_{tag}.npy", mmap_mode="r")[:, :, 0].reshape(-1, DZ)[sub]; a, b = squash(tr, z[i, j], z[:, 250:], k=k); pa, pb = squash(TP, P[i, j], P[:, 250:]); return np.concatenate([a, pa], -1), np.concatenate([b, pb], -1)
    L = np.load(f"{RUN}/look_{q}_{tag}.npz"); l, u = L[f"ahead|{n}|{r}|l"].astype(float), L[f"ahead|{n}|{r}|q"].astype(float); zt = np.load(f"{RUN}/z_train_{tag}.npy", mmap_mode="r").reshape(-1, 3, DZ)[sub].astype(float); tr = np.concatenate([zt[:, 1], zt[:, 2]], 1)
    if inp == "ahead": return squash(tr, l, u, k=k)
    if inp == "ahead_end": return squash(tr[:, DZ:], l[..., DZ:], u[..., DZ:], k=k)
    if inp == "ahead_plan": a, b = squash(tr, l, u, k=k); pa, pb = squash(TP, P[i, j], P[:, 250:]); return np.concatenate([a, pa], -1), np.concatenate([b, pb], -1)
    if inp == "ahead_seen": z = np.load(f"{RUN}/z_{q}_{tag}.npy"); return squash(tr, np.concatenate([z[i, j, 1], z[i, j, 2]], -1), u, k=k)     # learn what failing LOOKS like from the real after-pictures, then apply it to the forecast
    if inp == "ahead_seen_end": z = np.load(f"{RUN}/z_{q}_{tag}.npy"); return squash(tr[:, DZ:], z[i, j, 2], u[..., DZ:], k=k)


def job_few(a):
    import torch; torch.set_num_threads(1); q, seed, inp, n, r, cfgs = a; D, T, base = load(q); y = D["fail"][np.arange(len(D["fail"]))[:, None], pick(len(D["fail"]), n, r)].astype(float); out = {}
    for k in sorted({c[0] for c in cfgs}, key=str):
        X, Xq = few(q, seed, inp, n, r, k)
        for c in cfgs:
            if c[0] == k: out[c] = gpc(X, y, Xq, base, c[1], c[2])
    return (seed, inp, n, r), out
def job_big(a):
    q, seed, name, n, r, cfgs = a; D, T, base = load(q); L = np.load(f"{RUN}/look_{q}_s{seed}_{S}.npz"); j = pick(len(D["plan"]), n, r); i = np.arange(len(j))[:, None]; y = D["fail"][i, j].astype(float)
    if name == "pixels": l, u = L["pixels"][i, j], L["pixels"][:, 250:]
    elif name.endswith("_nomem"): l, u = L[name[:-6] + "|0"][i, j], L[name[:-6] + "|0"][:, 250:]
    else: l, u = L[f"{name}|{n}|{r}|l"], L[f"{name}|{n}|{r}|q"]
    return (seed, name, n, r), {c: platt(l.astype(float), y, u.astype(float), *c) for c in cfgs}


FEW = dict(hand=[None], dino_crop=KS, dino_full=KS, now=KS, ahead=KS, ahead_end=KS, ahead_plan=KS, ahead_seen=KS, ahead_seen_end=KS); BIG = ["pixels", "direct_own", "direct_wm", "direct_hand", "head_ahead", "head_all", "head_ahead_nomem", "head_all_nomem"]; ONE = ("hand", "dino_crop", "dino_full")      # ONE: does not depend on a world model
if __name__ == "__main__":
    q = sys.argv[1]; t0 = time.time(); truth = np.load(f"{RUN}/{q}_truth.npz"); o = truth["odds"][..., 0].astype(float); D, T, base = load(q); cf = f"{HERE}/choices.json"; few_in = [x for x in FEW if not x.startswith("dino") or os.path.exists(f"{RUN}/{x}_{q}.npy")]; ch = json.load(open(cf)) if q == "test" else {}
    jobs = [(job_few, (q, s, inp, n, r, [tuple(ch[f"{inp}|{n}"])] if ch else [(k, a, l) for k in FEW[inp] for a, l in GRID])) for inp in few_in for n, r in NS for s in (SEEDS if inp not in ONE else SEEDS[:1])] + [(job_big, (q, s, b, n, r, [tuple(ch[f"{b}|{n}"])] if ch else PL)) for b in BIG for n, r in NS for s in SEEDS]; R = {}
    with ProcessPoolExecutor(int(os.environ.get("JOBS", os.cpu_count() or 4))) as ex:
        for f in [ex.submit(f, a) for f, a in jobs]: k, v = f.result(); R[k] = v
    print(f"{time.time()-t0:.0f}s fitted")
    if not ch:
        for m in few_in + BIG:
            for n in (50, 100, 250):
                ks = [k for k in R if k[1] == m and k[2] == n]; sc = {c: np.mean([brier(R[k][c], o).mean() for k in ks]) for c in R[ks[0]]}; best = min(sc, key=sc.get); ch[f"{m}|{n}"] = best; print(f"{m:15s} {n:4d} {sc[best]:.4f} {best}")
        for n in (50, 100, 250):
            sc = {k: np.mean([brier(rate(D["fail"][np.arange(len(o))[:, None], pick(len(o), a, r)], o.shape[1], base, k), o).mean() for a, r in NS if a == n]) for k in (0, 2, 5, 10, 20, 40, 1e6)}; best = min(sc, key=sc.get); ch[f"rate|{n}"] = best; print("site average", n, round(sc[best], 4), best)
        print("floor (true odds known) %.4f   always the other sites' average %.4f" % ((o * (1 - o)).mean() * 40 / 39, brier(np.full(o.shape, base), o).mean())); json.dump(ch, open(cf, "w"), indent=1)
    if q == "test":
        out = {f"{m}|{n}|{r}|s{s}": list(v.values())[0].astype(np.float32) for (s, m, n, r), v in R.items()}
        for n, r in NS: out[f"rate|{n}|{r}|s0"] = rate(D["fail"][np.arange(len(o))[:, None], pick(len(o), n, r)], o.shape[1], base, ch[f"rate|{n}"]).astype(np.float32)
        for s in SEEDS:
            L = np.load(f"{RUN}/look_{q}_s{s}_{S}.npz")
            for n, r in NS: out[f"wrong|{n}|{r}|s{s}"] = sg(L[f"wrong|{n}|{r}|q"]).astype(np.float32)
        os.makedirs(f"{HERE}/../results", exist_ok=True); np.savez_compressed(f"{HERE}/../results/round1_raw.npz", odds=o.astype(np.float32), fail=truth["fail"], base=base, **out); print("saved", len(out))
