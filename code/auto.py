"""auto.py <split> <seed>      rival "label the logs yourself"

A company has the other sites' recordings without labels, and 50 to 250 labelled attempts at its own site. So it can do this without any forecast:
1. learn from the local attempts what a failed ending looks like (small Bayesian classifier on the codes of the later pictures),
2. let that label all 76,800 recordings from the other sites,
3. train an ordinary network on them: picture before the grab + plan -> failed or not. One output per scored site, so all sites train in one run.
"auto" sees the picture and the plan. "auto_mem" also gets the world model's site code, so the only thing it lacks is the forecast. Names ending in B answer the
second question (dropped, or tilted more than 20 degrees). Settings are chosen on the practice sites and kept in choices_auto_s<seed>.json."""
import os, sys, json, time, numpy as np, torch
from nets import *
import local; torch.set_default_dtype(torch.float32)
from local import squash
from look import NS, NA, pick
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); HERE = os.path.dirname(os.path.abspath(__file__)); STEPS = int(os.environ.get("STEPS", 3000)); K, W = 200, 48
q, seed = sys.argv[1], int(sys.argv[2]); tag = f"s{seed}"; t0 = time.time(); log = lambda *a: print(f"[auto {q} {tag}] {time.time() - t0:5.0f}s", *a, flush=True); torch.manual_seed(7000 + seed); rng = np.random.default_rng(7000 + seed); cf = f"{HERE}/choices_auto_{tag}.json"
D, TR = np.load(f"{RUN}/{q}.npz"), np.load(f"{RUN}/train.npz"); base = float(TR["fail"].mean()); Y = np.stack([D["fail"], D["fail"] | (D["tilt"] > 20)]).astype(float); S, N = D["plan"].shape[:2]; rows = np.arange(S)[:, None]
Z, ZT, L = np.load(f"{RUN}/z_{q}_{tag}.npy"), np.load(f"{RUN}/z_train_{tag}.npy"), np.load(f"{RUN}/look_{q}_{tag}.npz"); ZV, ZT = ZT, ZT[0]; some = rng.permutation(ZT.shape[0] * ZT.shape[1])[:8000]
ending = lambda z, both: (np.concatenate([z[..., 1, :], z[..., 2, :]], -1) if both else z[..., 2, :]).astype(float); end_train = {b: ending(ZT, b).reshape(-1, 128 if b else 64) for b in (0, 1)}


def gpc(*a):
    torch.set_default_dtype(torch.float64)
    try: return local.gpc(*a)
    finally: torch.set_default_dtype(torch.float32)


if q == "practice":                                                                       # choose the labeller by how well it reads endings at OTHER practice sites, which is its job
    others = np.stack([rng.choice(np.flatnonzero(np.repeat(np.arange(S), NA) != s), 1500, replace=False) for s in range(S)]); C = {}
    for n in (50, 100, 250):
        j = pick(S, n, 0); sc = [{}, {}]
        for both in (0, 1):
            e = ending(Z[:, :NA], both)
            for k in (6, 12, 24, 48):
                a, b = squash(end_train[both][some], e[rows, j], e.reshape(S * NA, -1)[others], k=k)
                for amp in (1, 2, 4):
                    for ls in (None, 1.5, 3):
                        for u in (0, 1): p = gpc(a, Y[u][rows, j], b, base, amp, ls); t = Y[u].reshape(-1)[others]; sc[u][both, k, amp, ls] = ((p - t) ** 2).mean(), ((p > .5) == t).mean()
        for u in (0, 1): best = min(sc[u], key=lambda c: sc[u][c][0]); C[f"label{'AB'[u]}|{n}"] = best; log(f"labels made from {n} local attempts, question {'AB'[u]}: right at other sites {sc[u][best][1]:.3f}, Brier {sc[u][best][0]:.4f}", best)
else: C = json.load(open(cf))

G = np.empty((len(ZT) * ZT.shape[1], 2, len(NS), S), np.float32)                            # guessed odds of failure: every training attempt, two questions, every pick of local attempts, every scored site
for u in (0, 1):
    for c, (n, r) in enumerate(NS):
        both, k, amp, ls = C[f"label{'AB'[u]}|{n}"]; j = pick(S, n, r); a, b = squash(end_train[both][some], ending(Z[:, :NA], both)[rows, j], end_train[both], k=k)
        for s in range(S): G[:, u, c, s] = gpc(a[[s]], Y[u][rows, j][[s]], b[None], base, amp, ls)[0]
log("labelled", G.shape)

T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32); P, z = plan_in(T(TR["plan"])), T(ZV); G = torch.from_numpy(G.reshape(*ZT.shape[:2], -1)); w = World().eval(); m = torch.load(f"{RUN}/memory_{tag}.pt"); w.read.load_state_dict(m["read"]); w.requires_grad_(False)
F2 = dict(auto=Trunk(DZ, G.shape[-1], 0), auto_mem=Trunk(DZ, G.shape[-1], DC)); O = {k: adam(f.parameters(), 1e-3, STEPS) for k, f in F2.items()}; PQ, ZQ = plan_in(T(D["plan"])), T(Z[:, :, 0]); marks = [STEPS // 4, STEPS // 2, 3 * STEPS // 4, STEPS]; out = {}
for _, o, _ in O.values(): o.param_groups[0]["weight_decay"] = .03


def answers(k, f):
    """Every scored site reads only its own output: log-odds for the scored grabs and for its local attempts."""
    o = {}
    with torch.no_grad():
        for c, (n, r) in enumerate(NS):
            j = pick(S, n, r)
            for part, a in (("q", np.tile(np.arange(NA, N), (S, 1))), ("l", j)):
                site = torch.zeros(S, a.shape[1], 0) if k == "auto" else T(L[f"site|{n}|{r}|{part}"]); y = f(ZQ[rows, a], PQ[rows, a], site).view(S, a.shape[1], 2, len(NS), S)
                for u in (0, 1): o[f"{k}{'B' * u}|{n}|{r}|{part}"] = y[torch.arange(S), :, u, c, torch.arange(S)].numpy()
            if q == "practice" and n < 250:                                                  # labelled practice attempts that were not among the local ones: used to choose when to stop
                rest = np.stack([np.setdiff1d(np.arange(NA), a) for a in j]); site = torch.zeros(S, rest.shape[1], 0) if k == "auto" else T(L[f"site|{n}|{r}|q"][:, :1]).expand(-1, rest.shape[1], -1); y = f(ZQ[rows, rest], PQ[rows, rest], site).view(S, rest.shape[1], 2, len(NS), S)
                for u in (0, 1): o[f"stop|{'AB'[u]}|{n}|{r}"] = ((y[torch.arange(S), :, u, c, torch.arange(S)].sigmoid().numpy() - Y[u][rows, rest]) ** 2).mean()
    return o


for it in range(1, STEPS + 1):
    v = torch.randint(len(z), (W,))[:, None]; i = torch.randint(len(P), (W,))[:, None]; j = torch.rand(W, P.shape[1]).argsort(1); a, p, g = z[v, i, j], P[i, j], G[i, j[:, K:]]; keep = torch.arange(K)[None] < torch.exp(torch.rand(W, 1) * np.log(K + 1))
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): site = w.read(torch.cat([a[:, :K].flatten(2), p[:, :K]], -1), keep)[:, None].expand(-1, a.shape[1] - K, -1)
    for k, f in F2.items(): step(F.binary_cross_entropy_with_logits(f(a[:, K:, 0], p[:, K:], site[..., :0] if k == "auto" else site), g), *O[k])
    if it in marks:
        for k, f in F2.items(): out[k, marks.index(it)] = answers(k, f)
        log(it, {k: round(float(np.mean([v for x, v in out[k, marks.index(it)].items() if x.startswith("stop|A")])), 4) for k in F2} if q == "practice" else "")
if q == "practice":
    for k in F2: C[f"stop|{k}"] = int(np.argmin([np.mean([v for x, v in out[k, h].items() if x.startswith("stop|")]) for h in range(4)]))
    json.dump(C, open(cf, "w"), indent=1); log({k: v for k, v in C.items() if k.startswith("stop")})
np.savez(f"{RUN}/auto_{q}_{tag}.npz", **{k: v for m in F2 for k, v in out[m, C[f"stop|{m}"]].items() if not k.startswith("stop")}); log("saved")
