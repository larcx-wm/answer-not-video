"""auto.py <split> <seed>      rival "label the logs yourself"

A company has the other sites' recordings without labels, and 50 to 250 labelled attempts at its own site. So it can do this without any forecast:
1. learn from the local attempts what a failed ending looks like (small Bayesian classifier on the world model's codes of the later pictures or on DINOv2's),
2. let that label all 76,800 recordings from the other sites,
3. train an ordinary network on them: picture before the grab + plan -> failed or not. One output per scored site, so all sites train in one run.
auto        sees the picture (the world model's code of it) and the plan
auto_plan   sees only the plan
auto_own    has an eye of its own, trained on the same guessed labels (train.py autoeye, then "auto.py <split> own" collects it)
auto_mem    like auto, but also gets the world model's site code, so the only thing it lacks is the forecast
auto_ahead  like auto_mem, and also gets the forecast. This one counts as a world model: the same trick with the forecast on top
Each is the average of three networks from different random starts, because the forecast is an average of three as well.
Names ending in B answer the second question (dropped, or tilted more than 20 degrees). Settings are chosen on the practice sites and kept in choices_auto_s<seed>.json."""
import os, sys, json, time, numpy as np, torch
from nets import *
import local; torch.set_default_dtype(torch.float32)
from local import squash, platt
from look import NS, NA, pick
from train import Forecaster, K, W
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); HERE = os.path.dirname(os.path.abspath(__file__)); LENGTHS = [int(os.environ["STEPS"])] if "STEPS" in os.environ else [300, 600, 1200]      # numbers of training steps to try; if the longest does best, one twice as long as well
q, seed = sys.argv[1], int(sys.argv[2]); tag = f"s{seed}"; t0 = time.time(); log = lambda *a: print(f"[auto {q} {tag}] {time.time() - t0:5.0f}s", *a, flush=True); torch.manual_seed(7000 + seed); rng = np.random.default_rng(7000 + seed); cf = f"{HERE}/choices_auto_{tag}.json"
D, TR = np.load(f"{RUN}/{q}.npz"), np.load(f"{RUN}/train.npz"); base = float(TR["fail"].mean()); Y = np.stack([D["fail"], D["fail"] | (D["tilt"] > 20)]).astype(float); S, N = D["plan"].shape[:2]; rows = np.arange(S)[:, None]
Z, ZT, L = np.load(f"{RUN}/z_{q}_{tag}.npy"), np.load(f"{RUN}/z_train_{tag}.npy"), np.load(f"{RUN}/look_{q}_{tag}.npz"); ZV, ZT = ZT, ZT[0]; some = rng.permutation(ZT.shape[0] * ZT.shape[1])[:8000]
DE = {q: np.load(f"{RUN}/dino_all_{q}.npy", mmap_mode="r")[:, :NA, 2], "train": np.load(f"{RUN}/dino_all_train.npy", mmap_mode="r")[0, :, :, 2]}
def ending(f, both):
    """What an ending is read from. 0: the world model's code of the last picture, 1: of both later pictures, 2: DINOv2 on the last picture, 3: the 64 strongest directions of that (the untrained half of the world model's code)."""
    z = ZT if f == "train" else Z[:, :NA]; return np.asarray(DE[f] if both == 2 else z[..., 2, DW - 64:] if both == 3 else np.concatenate([z[..., 1, :], z[..., 2, :]], -1) if both else z[..., 2, :], dtype=float)
end_train = lambda b: ending("train", b).reshape(ZT.shape[0] * ZT.shape[1], -1)


if sys.argv[3:] == ["own"]:                                                               # collect the version with an eye of its own
    starts = [9] if seed == 9 else [0, 1, 2]; cf = f"{HERE}/choices_auto_own.json"; mask = lambda j: ~np.isin(np.arange(NA)[None] + 1000 * np.arange(S)[:, None], j + 1000 * np.arange(S)[:, None])
    def own(n): A = [np.load(f"{RUN}/autoeye_{q}_s{s}_{n}.npz") for s in starts]; return A[0]["at"].tolist(), sum(a["odds"] for a in A) / len(A)
    if q == "practice":                                                                      # how many steps, and when to stop: judged on labelled practice attempts that were not among the local ones
        def late(o, u, c, n, r): j = pick(S, n, r); p = platt(o[rows, j, u, c].astype(float), Y[u][rows, j], o[:, :NA, u, c].astype(float), .3, .6); return ((p - Y[u][:, :NA]) ** 2)[mask(j)].mean()
        tried = {}
        for n in sorted(int(f.split("_")[-1][:-4]) for f in os.listdir(RUN) if f.startswith(f"autoeye_{q}_s{starts[0]}_")): at, od = own(n); tried |= {(n, i): float(np.mean([late(o, u, c, m, r) for u in (0, 1) for c, (m, r) in enumerate(NS) if m < 250])) for i, o in zip(at, od)}; log("own eye,", n, "steps, by moment", {i: round(tried[n, i], 4) for i in at})
        json.dump(dict(stop=min(tried, key=tried.get), tried=[[*k, v] for k, v in tried.items()]), open(cf, "w"), indent=1)
    n, i = json.load(open(cf))["stop"]; at, od = own(n); v = od[at.index(i)]; np.savez(f"{RUN}/auto_own_{q}.npz", **{f"auto_own{'B' * u}|{n}|{r}|{part}": v[:, :, u, c][rows, a] for u in (0, 1) for c, (n, r) in enumerate(NS) for part, a in (("q", np.tile(np.arange(NA, N), (S, 1))), ("l", pick(S, n, r)))}); log("saved", n, "steps, stopped at", i); sys.exit()


def gpc(*a):
    torch.set_default_dtype(torch.float64)
    try: return local.gpc(*a)
    finally: torch.set_default_dtype(torch.float32)


if q == "practice":                                                                       # choose the labeller by how well it reads endings at OTHER practice sites, which is its job
    others = np.stack([rng.choice(np.flatnonzero(np.repeat(np.arange(S), NA) != s), 1500, replace=False) for s in range(S)]); C = {}
    for n in (50, 100, 250):
        j = pick(S, n, 0); sc = [{}, {}]
        for both in (0, 1, 2, 3):
            e = ending(q, both); et = end_train(both)[some]
            for k in (3, 6, 12, 24, 48, None):
                a, b = squash(et, e[rows, j], e.reshape(S * NA, -1)[others], k=k)
                for amp in (1, 2, 4, 8):
                    for ls in (None, 1.5, 3):
                        for u in (0, 1): p = gpc(a, Y[u][rows, j], b, base, amp, ls); t = Y[u].reshape(-1)[others]; sc[u][both, k, amp, ls] = ((p - t) ** 2).mean(), ((p > .5) == t).mean()
        for u in (0, 1): best = min(sc[u], key=lambda c: sc[u][c][0]); C[f"label{'AB'[u]}|{n}"] = best; log(f"labels made from {n} local attempts, question {'AB'[u]}: right at other sites {sc[u][best][1]:.3f}, Brier {sc[u][best][0]:.4f}", best)
else: C = json.load(open(cf))

G = np.empty((len(ZT) * ZT.shape[1], 2, len(NS), S), np.float32)                            # guessed odds of failure: every training attempt, two questions, every pick of local attempts, every scored site
for u in (0, 1):
    for c, (n, r) in enumerate(NS):
        both, k, amp, ls = C[f"label{'AB'[u]}|{n}"]; j = pick(S, n, r); et = end_train(both); a, b = squash(et[some], ending(q, both)[rows, j], et, k=k)
        for s in range(S): G[:, u, c, s] = gpc(a[[s]], Y[u][rows, j][[s]], b[None], base, amp, ls)[0]
del et, a, b; log("labelled", G.shape)
if seed in (0, 9): np.save(f"{RUN}/auto_labels_{q}.npy", G.astype(np.float16))

T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32); P, z = plan_in(T(TR["plan"])), T(ZV); G = torch.from_numpy(G.reshape(*ZT.shape[:2], -1)); fc = Forecaster(seed, len(P)); w = fc.full; am, sd = T(ZT[..., 1:, :].mean((0, 1))).flatten(), T(ZT[..., 1:, :].std((0, 1))).flatten() + 1e-3
SIZE = dict(auto=(DW, 0), auto_plan=(DW, 0), auto_mem=(DW, DC), auto_ahead=(3 * DW, DC)); NOSITE = ("auto", "auto_plan"); PQ, ZQ = plan_in(T(D["plan"])), T(Z[:, :, 0]); best = {}
def see(k, z, a): return z * 0 if k == "auto_plan" else torch.cat([z, (a - am) / sd], -1) if k == "auto_ahead" else z


def fixed(l, y, x): return platt(l.astype(float), y, x.astype(float), .3, .6)                                 # the two-number correction with middle settings. Lengths and moments are judged after it, because that is how the networks compete
def answers(k, fs):
    """Every scored site reads only its own output: log-odds for the scored grabs and for its local attempts."""
    o = {}; f = lambda *x: sum(g(*x) for g in fs) / len(fs)
    with torch.no_grad():
        for c, (n, r) in enumerate(NS):
            j = pick(S, n, r)
            for part, a in (("q", np.tile(np.arange(NA, N), (S, 1))), ("l", j)):
                site = torch.zeros(S, a.shape[1], 0) if k in NOSITE else T(L[f"site|{n}|{r}|{part}"]); y = f(see(k, ZQ[rows, a], T(L[f"ahead|{n}|{r}|{part}"])), PQ[rows, a], site).view(S, a.shape[1], 2, len(NS), S)
                for u in (0, 1): o[f"{k}{'B' * u}|{n}|{r}|{part}"] = y[torch.arange(S), :, u, c, torch.arange(S)].numpy()
            if q == "practice" and n < 250:                                                  # labelled practice attempts that were not among the local ones: used to choose when to stop
                rest = np.stack([np.setdiff1d(np.arange(NA), a) for a in j]); site = torch.zeros(S, rest.shape[1], 0) if k in NOSITE else T(L[f"site|{n}|{r}|q"][:, :1]).expand(-1, rest.shape[1], -1); y = f(see(k, ZQ[rows, rest], T(L[f"rest|{n}|{r}"])), PQ[rows, rest], site).view(S, rest.shape[1], 2, len(NS), S)
                for u in (0, 1): o[f"stop|{'AB'[u]}|{n}|{r}"] = ((fixed(o[f"{k}{'B' * u}|{n}|{r}|l"], Y[u][rows, j], y[torch.arange(S), :, u, c, torch.arange(S)].numpy()) - Y[u][rows, rest]) ** 2).mean()
    return o


def train(n, use, until=0):
    """Trains the networks in `use` for n steps on the same batches. On the practice sites the best moment is kept, elsewhere the answers at the moment chosen there."""
    torch.manual_seed(7000 + seed + n); F2 = {k: [Trunk(d, G.shape[-1], c) for _ in range(3)] for k, (d, c) in SIZE.items()}; O = {k: [adam(f.parameters(), 1e-3, n) for f in fs] for k, fs in F2.items()}
    for _, o, _ in sum(O.values(), []): o.param_groups[0]["weight_decay"] = .03
    for it in range(1, (until or n) + 1):
        v = torch.randint(len(z), (W,))[:, None]; i = torch.randint(len(P), (W,))[:, None]; j = torch.rand(W, P.shape[1]).argsort(1); a, p, g = z[v, i, j], P[i, j], G[i, j[:, K:]]; keep = torch.arange(K)[None] < torch.exp(torch.rand(W, 1) * np.log(K + 1))
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): site = w.read(torch.cat([a[:, :K].flatten(2), p[:, :K]], -1), keep)[:, None].expand(-1, a.shape[1] - K, -1)
        ah = fc.unseen(i[:, 0], a, p, keep)
        for k in use:
            x = see(k, a[:, K:, 0], ah), p[:, K:], site[..., :0] if k in NOSITE else site
            for f, o in zip(F2[k], O[k]): step(F.binary_cross_entropy_with_logits(f(*x), g), *o)
        if q != "practice":
            for k in use:
                if [n, it] == C[f"stop|{k}"]: best[k] = (0, [n, it], answers(k, F2[k]))
        elif it % max(1, n // 6) == 0 or it == n:
            for k in use:
                o = answers(k, F2[k]); v = float(np.mean([x for m, x in o.items() if m.startswith("stop|")]))
                if v < best.get(k, (9,))[0]: best[k] = (v, [n, it], o)
            if it % (n // 2 or 1) == 0: log(it, "of", n, "best so far, both questions together", {k: (round(b[0], 4), b[1]) for k, b in best.items()})


if q == "practice":
    for n in LENGTHS: train(n, list(SIZE))
    more = [k for k, b in best.items() if b[1][0] == LENGTHS[-1]]
    if more and len(LENGTHS) > 1: train(2 * LENGTHS[-1], more)
    C |= {f"stop|{k}": b[1] for k, b in best.items()}; json.dump(C, open(cf, "w"), indent=1); log({k: v for k, v in C.items() if k.startswith("stop")})
else:
    for n in sorted({C[f"stop|{k}"][0] for k in SIZE}): use = [k for k in SIZE if C[f"stop|{k}"][0] == n]; train(n, use, max(C[f"stop|{k}"][1] for k in use)); log(n, "steps", use)
np.savez(f"{RUN}/auto_{q}_{tag}.npz", **{k: v for b in best.values() for k, v in b[2].items() if not k.startswith("stop")}); log("saved")
