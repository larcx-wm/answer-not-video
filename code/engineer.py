"""engineer.py <split> [seeds]      ordinary methods that learn from the other sites' labels, without a memory network

trees       boosted trees on the exact measurements (later corrected with two numbers from the local attempts)
trees_aim   the same after correcting the plan for the site's aim error, seen on the local attempts after the hand closed
site        a small network with a hidden three-number code per site. At a new site the code is worked out from the local labels with Bayes' rule
site_aim    the same with the aim correction
site_dials  the same, but the code is the true settings of the training sites (friction, weight, grip, calibration, shake). Generous
site_z      the same method on what the world model's eye sees plus the plan, for each world model. This one competes with the picture methods"""
import os, sys, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
import gen
from local import measure, plan_np; torch.set_default_dtype(torch.float32)
from look import NS, NA, pick
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); q = sys.argv[1]; SEEDS = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0,1,2").split(",")]; t0 = time.time(); logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
D, TR = np.load(f"{RUN}/{q}.npz"), np.load(f"{RUN}/train.npz"); S, N = D["plan"].shape[:2]; ST, NT = TR["plan"].shape[:2]; rows = np.arange(S)[:, None]; Yt = TR["fail"].astype(np.float32); O = {}; T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)


def aimed(D, j):
    """Measurements after moving the plan by the average aim error of attempts j at the site. An attempt never corrects itself, and the correction is pulled slightly to zero."""
    P = D["plan"].astype(float); s = D["shift"]; i = np.arange(len(P))[:, None]; n = j.shape[1]; tot = s[i, j].sum(1, keepdims=True); b = np.repeat(tot / (n + 1), P.shape[1], 1); b[i, j] = (tot - s[i, j]) / n; P[..., :3] += b; return measure(D["scene"], P)


class Coded(nn.Module):
    def __init__(s, d, e, h=128): super().__init__(); s.f = nn.Sequential(nn.Linear(d + e, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
    def forward(s, x, e): return s.f(torch.cat([x, e], -1))[..., 0]


LEN = dict(site=2500, site_aim=2500, site_dials=2500, site_z=1200)                          # numbers of training steps, picked on the practice sites from 600, 1200, 2500 and 5000
def bayes(X, XQ, name, true=None, prior=None, fits=3, pull=.01):
    """X: training sites x attempts x numbers. XQ(n, r) -> measurements of the split. Averages the odds over the site codes that fit the local labels."""
    m, s = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6; Xt = T((X - m) / s).flatten(0, 1); site = torch.arange(ST).repeat_interleave(X.shape[1]); yt = T(np.tile(Yt, (1, X.shape[1] // NT))).flatten(); acc = {}; steps = int(os.environ.get("BAYES", LEN[name.split("_s")[0] if name.startswith("site_z") else name]))
    for fit in range(fits):
        torch.manual_seed(100 * fit + 1); E = nn.Parameter(.1 * torch.randn(ST, 3)) if true is None else T(true); f = Coded(X.shape[-1], E.shape[1]); ps = [*f.parameters()] + ([E] if true is None else []); o = torch.optim.AdamW([dict(params=f.parameters(), weight_decay=.01)] + ([dict(params=[E], weight_decay=0, lr=1e-2)] if true is None else []), 2e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
        for _ in range(steps):
            i = torch.randint(len(Xt), (2048,)); e = E[site[i]]; l = F.binary_cross_entropy_with_logits(f(Xt[i], e), yt[i]) + (pull * (e ** 2).sum(1).mean() if true is None else 0); o.zero_grad(); l.backward(); o.step(); sch.step()
        with torch.no_grad():
            if true is None: c = E.detach(); draws = c.mean(0) + torch.randn(400, 3) @ torch.linalg.cholesky(torch.cov(c.T) + 1e-5 * torch.eye(3)).T
            else: draws = T(prior)
            for n, r in NS:                                                                  # weigh every draw by how well it explains the local labels, then ask 256 draws picked by weight
                x = T((XQ(n, r) - m) / s); j = pick(S, n, r); y = T(D["fail"][rows, j]); od = []
                for k in range(S): g = f(x[k][j[k]][None].expand(len(draws), -1, -1), draws[:, None].expand(-1, n, -1)); a = torch.softmax(-F.binary_cross_entropy_with_logits(g, y[k].expand(len(draws), -1), reduction="none").sum(1), 0); d = draws[torch.multinomial(a, 256, replacement=True)]; od.append(f(x[k][NA:][None].expand(256, -1, -1), d[:, None].expand(-1, N - NA, -1)).sigmoid().mean(0))
                acc[n, r] = acc.get((n, r), 0) + torch.stack(od).numpy() / fits
    for (n, r), p in acc.items(): O[f"{name}|{n}|{r}|q"] = logit(p).astype(np.float32)
    print(f"{time.time() - t0:.0f}s", name, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); jt = np.stack([np.random.default_rng(50 + s).permutation(NT)[:50] for s in range(ST)]); plain, aim_t = TR["hand"].astype(float), aimed(TR, jt); fixed = {k: aimed(D, pick(S, *k)) for k in NS}
    for name, X, XQ in (("trees", plain, lambda n, r: D["hand"]), ("trees_aim", aim_t, lambda n, r: fixed[n, r])):
        t = HistGradientBoostingClassifier(learning_rate=.05, max_iter=400, max_leaf_nodes=24, min_samples_leaf=60, l2_regularization=1., early_stopping=False, random_state=0).fit(X.reshape(-1, 21), Yt.ravel())
        for n, r in NS: p = t.predict_proba(XQ(n, r).reshape(-1, 21))[:, 1].reshape(S, N); O[f"{name}|{n}|{r}|l"] = logit(p[rows, pick(S, n, r)]).astype(np.float32); O[f"{name}|{n}|{r}|q"] = logit(p[:, NA:]).astype(np.float32)
        print(f"{time.time() - t0:.0f}s", name, flush=True)
    bayes(plain, lambda n, r: D["hand"], "site"); bayes(aim_t, lambda n, r: fixed[n, r], "site_aim")
    dial = lambda st: np.r_[np.log([st["mu"], st["dens"], st["grip"], st["shake"]]), st["bias"]]; E = np.stack([dial(gen.site_of("train", s)) for s in range(ST)]); m, s = E.mean(0), E.std(0); lo, hi = (E.min(0) - m) / s, (E.max(0) - m) / s
    bayes(plain, lambda n, r: D["hand"], "site_dials", (E - m) / s, lo + (hi - lo) * np.random.default_rng(3).random((2000, 7)))
    for seed in SEEDS:                                                                       # all versions of the training pictures, as the networks get them
        zt = np.load(f"{RUN}/z_train_s{seed}.npy")[..., 0, :]; X = np.concatenate([np.concatenate([v, plan_np(TR["plan"])], -1) for v in zt], 1).astype(float); zq = np.concatenate([np.load(f"{RUN}/z_{q}_s{seed}.npy")[:, :, 0], plan_np(D["plan"])], -1).astype(float); bayes(X, lambda n, r: zq, f"site_z_s{seed}")
    np.savez(f"{RUN}/engineer_{q}.npz", **O); print("saved")
