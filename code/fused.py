"""fused.py table <start>                      what the world model of that start says about every training attempt (once, for all splits)
fused.py <split> <run> [steps]              trains the networks. On the practice sites `steps` is the length to try
fused.py <split> collect                    averages the three runs. On the practice sites it also chooses the length and the moment

Two more versions of "label the logs yourself" (auto.py), added after its version with an eye of its own had become the best rival on the practice sites. Same guessed labels, same way of training that eye (train.py autoeye).
auto_ownmem     an eye of its own, and the world model's site code. A rival: the only thing it lacks is the forecast
auto_ownahead   the same, and also the forecast. This one counts as a world model
One run trains one eye with these two networks for each of the three world models, so both kinds of network shape the eye and the two versions differ in the forecast, each stopped at its own best moment.
The answers are the average of three runs, as for auto_own."""
import os, sys, json, time, numpy as np, torch
from nets import *
import local; torch.set_default_dtype(torch.float32)
from local import platt
from look import NS, NA, pick
from train import Forecaster, RUN, K, W, B, T, pictures, grab, shifted, coloured
HERE = os.path.dirname(os.path.abspath(__file__)); cf = f"{HERE}/choices_auto_fused.json"; what, run = sys.argv[1:3]; t0 = time.time(); log = lambda *a: print(f"[fused {what} {run}] {time.time() - t0:5.0f}s", *a, flush=True)
STARTS = [int(s) for s in os.environ.get("STARTS", "0,1,2").split(",")]; KINDS = ("auto_ownmem", "auto_ownahead"); ROUNDS = 4; TR = np.load(f"{RUN}/train.npz"); P = plan_in(T(TR["plan"])); A = P.shape[1]
def norm(s): z = np.load(f"{RUN}/z_train_s{s}.npy", mmap_mode="r")[0][..., 1:, :]; return T(z.mean((0, 1))).flatten(), T(z.std((0, 1))).flatten() + 1e-3


def table(s):
    """The forecast and the site code for every training attempt, each time with another random number of other attempts of that site in memory. No attempt is in its own memory, and the forecast comes from the half model that never saw the site."""
    torch.manual_seed(8000 + s); z, fc, (am, sd) = T(np.load(f"{RUN}/z_train_s{s}.npy")), Forecaster(s, len(P)), norm(s); O = np.lib.format.open_memmap(f"{RUN}/table_s{s}.tmp.npy", "w+", np.float16, (ROUNDS, len(P), A, 2 * DW + DC))
    for r in range(ROUNDS):
        for i in torch.arange(len(P)).split(W):
            order = torch.rand(len(i), A).argsort(1)
            for h in range(0, A, A - K):
                j = order.roll(h, 1); v = torch.randint(len(z), (len(i),))[:, None]; a, p = z[v, i[:, None], j], P[i[:, None], j]; keep = torch.arange(K)[None] < torch.exp(torch.rand(len(i), 1) * np.log(K + 1))
                with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): site = fc.full.read(torch.cat([a[:, :K].flatten(2), p[:, :K]], -1), keep)[:, None].expand(-1, A - K, -1)
                O[r, i[:, None].numpy(), j[:, K:].numpy()] = torch.cat([(fc.unseen(i, a, p, keep) - am) / sd, site], -1).numpy()
        log("round", r + 1, "of", ROUNDS)
    O.flush(); os.replace(f"{RUN}/table_s{s}.tmp.npy", f"{RUN}/table_s{s}.npy")


def train(n, moments):
    """n steps in all, answers at the given moments, stopped after the last one."""
    torch.manual_seed(100000 * (int(run) + 1) + 80 + n); np.random.seed(100000 * (int(run) + 1) + 80 + n); D = np.load(f"{RUN}/{what}.npz"); PQ, S, N = plan_in(T(D["plan"])), *D["plan"].shape[:2]; rows = np.arange(S)[:, None]; G = np.load(f"{RUN}/auto_labels_{what}.npy"); G = G.reshape(len(G), -1); I = pictures("train").reshape(-1, 3, 64, 64, 3); Q = pictures(what); p = P.flatten(0, 1)
    tab = {s: np.load(f"{RUN}/table_s{s}.npy", mmap_mode="r") for s in STARTS}; L = {s: np.load(f"{RUN}/look_{what}_s{s}.npz") for s in STARTS}; am = {s: norm(s) for s in STARTS}; e = Eye(); F2 = {(k, s): Trunk(DZ + 2 * DW * (k == KINDS[1]), G.shape[1]) for s in STARTS for k in KINDS}; ps, o, sch = adam([*e.parameters(), *(x for f in F2.values() for x in f.parameters())], 1e-3, n); o.param_groups[0]["weight_decay"] = .05; O = {}
    for it in range(1, max(moments) + 1):
        i = np.random.randint(len(I), size=2 * B); r = np.random.randint(ROUNDS, size=2 * B); z = e(coloured(shifted(grab(I, i, 0)))); g = T(G[i]); l = 0
        for s in STARTS:
            x = T(tab[s][r, i // A, i % A]); ah, site = x[:, :2 * DW], x[:, 2 * DW:]
            for k in KINDS: l = l + F.binary_cross_entropy_with_logits(F2[k, s](torch.cat([z, ah], -1) if k == KINDS[1] else z, p[i], site), g) / len(F2)
        step(l, ps, o, sch)
        if it not in moments: continue
        e.eval()
        with torch.no_grad():
            z = torch.stack([e(torch.from_numpy(np.array(Q[s, :, 0]))) for s in range(S)])
            for s in STARTS:
                for c, (m, q) in enumerate(NS):
                    j = pick(S, m, q)
                    for part, a in (("q", np.tile(np.arange(NA, N), (S, 1))), ("l", j)) + ((("rest", np.stack([np.setdiff1d(np.arange(NA), x) for x in j])),) if what == "practice" and m < NA else ()):
                        ah = (T(L[s][f"ahead|{m}|{q}|{part}" if part != "rest" else f"rest|{m}|{q}"]) - am[s][0]) / am[s][1]; site = T(L[s][f"site|{m}|{q}|{'q' if part == 'rest' else part}"]); site = site[:, :1].expand(-1, a.shape[1], -1) if part == "rest" else site
                        for k in KINDS:
                            y = F2[k, s](torch.cat([z[rows, a], ah], -1) if k == KINDS[1] else z[rows, a], PQ[rows, a], site).view(S, a.shape[1], 2, len(NS), S)[torch.arange(S), :, :, c, torch.arange(S)].numpy()             # every scored site reads only its own output
                            for u in (0, 1): O[f"{it}|{s}|{k}{'B' * u}|{m}|{q}|{part}"] = y[..., u]
        e.train(); log(it, "of", n, "loss", round(l.item(), 4))
    np.savez(f"{RUN}/fused_{what}_{run}_{n}.npz", at=np.array(moments), **O)


if what == "table": table(int(run)); log("saved")
elif run != "collect":
    if what == "practice": n = int(sys.argv[3]); top = int(os.environ.get("UNTIL", min(n, 8000))); train(n, list(range(max(1, n // 14), top + 1, max(1, n // 14))) if n < 7000 else list(range(1000, top + 1, 1000)))
    else:
        C = json.load(open(cf))
        for n in sorted({C[k][0] for k in KINDS}): train(n, sorted({C[k][1] for k in KINDS if C[k][0] == n}))
else:
    runs = [int(r) for r in os.environ.get("RUNS", "0,1,2").split(",")]; mean = lambda n, key: sum(X[n][r][key] for r in runs) / len(runs); lengths = lambda ns: {n: {r: np.load(f"{RUN}/fused_{what}_{r}_{n}.npz") for r in runs} for n in ns}
    if what == "practice":
        X = lengths(sorted(int(f.split("_")[-1][:-4]) for f in os.listdir(RUN) if f.startswith(f"fused_{what}_{runs[0]}_"))); D = np.load(f"{RUN}/{what}.npz"); Y = np.stack([D["fail"], D["fail"] | (D["tilt"] > 20)]).astype(float); S = Y.shape[1]; rows = np.arange(S)[:, None]; C = {}
        def late(n, i, k, s, u, m, q): j = pick(S, m, q); key = f"{i}|{s}|{k}{'B' * u}|{m}|{q}|"; rest = np.stack([np.setdiff1d(np.arange(NA), a) for a in j]); return ((platt(mean(n, key + "l").astype(float), Y[u][rows, j], mean(n, key + "rest").astype(float), .3, .6) - Y[u][rows, rest]) ** 2).mean()   # judged as auto.py does: on labelled practice attempts that were not among the local ones, after the two-number correction
        for k in KINDS:                                                                   # at 14,000 steps only the moments that auto_own had too: every 2,000
            tried = {(n, int(i)): float(np.mean([late(n, i, k, s, u, m, q) for s in STARTS for u in (0, 1) for m, q in NS if m < NA])) for n in X for i in X[n][runs[0]]["at"] if n < 14000 or i % (n // 7) == 0}; C[k] = min(tried, key=tried.get); C[f"tried|{k}"] = [[*a, v] for a, v in tried.items()]; log(k, "stop at", C[k], {a: round(v, 4) for a, v in tried.items()})
        json.dump(C, open(cf, "w"), indent=1)
    else: C = json.load(open(cf)); X = lengths(sorted({C[k][0] for k in KINDS}))
    for s in STARTS: np.savez(f"{RUN}/auto_fused_{what}_s{s}.npz", **{f"{k}{'B' * u}|{m}|{q}|{part}": mean(C[k][0], f"{C[k][1]}|{s}|{k}{'B' * u}|{m}|{q}|{part}") for k in KINDS for u in (0, 1) for m, q in NS for part in "ql"})
    log("saved")
