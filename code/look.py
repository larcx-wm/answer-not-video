"""Runs the networks once for a split and stores everything the methods need (no scoring here).   look.py <practice|test> <seed> [sites]
For n = 50, 100, 250 local attempts and three random picks of them (one for 250): forecasts for the scored grabs with all n in memory,
and for the n local attempts themselves with the other four fifths in memory, so no attempt is judged by a model that has already seen how it ended."""
import sys, os, numpy as np, torch
from nets import *
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); dev = device(); NS = [(50, 0), (50, 1), (50, 2), (100, 0), (100, 1), (100, 2), (250, 0)]
def pick(S, n, r): g = np.random.default_rng(9000 + r); return np.stack([g.permutation(250)[:n] for _ in range(S)])
if __name__ == "__main__":
    q, seed = sys.argv[1], int(sys.argv[2]); S = int(sys.argv[3]) if len(sys.argv) > 3 else 320; tag = f"s{seed}_{S}"; D = np.load(f"{RUN}/{q}.npz"); NA = 250; T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev); P, Y = plan_in(T(D["plan"])), T(D["fail"]); B = len(P); L = lambda f: torch.load(f"{RUN}/{f}_{tag}.pt", map_location=dev); O = {}
    Z = T(np.load(f"{RUN}/z_{q}_{tag}.npy")); X = T(np.load(f"{RUN}/x_{q}_{tag}.npy")); H = T(D["hand"])[:, :, None]
    w = World().to(dev).eval(); m = L("memory"); w.read.load_state_dict(m["read"]); w.f.load_state_dict(m["f"]); di = dict(ahead=2 * DZ + DP, all=3 * DZ + DP + DC); heads = {}
    for k, d in di.items(): heads[k] = nn.Sequential(nn.Linear(d, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 1)).to(dev).eval(); heads[k].load_state_dict(L(f"head_{k}"))
    dirs = {}
    for k, V in (("own", X), ("wm", Z), ("hand", H)): c = L(f"direct_{k}"); d = Direct(V.shape[-1], k != "hand").to(dev).eval(); d.load_state_dict(c["d"]); dirs[k] = (d, (V - c["m"]) / c["s"])
    px = L("pixels"); f = Trunk(DZ, 1, 0).to(dev).eval(); f.load_state_dict(px["f"])
    def run(mem, ask, keep):                                                              # mem, ask: (B, k) numbers of attempts
        i = torch.arange(B, device=dev)[:, None]; mem, ask = torch.as_tensor(mem, device=dev), torch.as_tensor(ask, device=dev); g = lambda V, j: V[i, j]; c = w.read(torch.cat([g(Z, mem).flatten(2), g(P, mem)], -1), keep)[:, None].expand(-1, ask.shape[1], -1); z1, z2 = w.f(g(Z, ask)[:, :, 0], g(P, ask), c); a = torch.cat([z1, z2, g(P, ask)], -1); o = dict(ahead=torch.cat([z1, z2], -1), head_ahead=heads["ahead"](a)[..., 0], head_all=heads["all"](torch.cat([a, g(Z, ask)[:, :, 0], c], -1))[..., 0])
        for k, (d, V) in dirs.items(): o["direct_" + k] = d(g(V, ask)[:, :, 0], g(P, ask), g(V, mem), g(P, mem), Y[i, mem], keep)
        return o
    with torch.no_grad():
        Qs = np.tile(np.arange(NA, P.shape[1]), (B, 1)); O["pixels"] = f(X[:, :, 0], P, X.new_zeros((*X.shape[:2], 0)))[..., 0].cpu().numpy(); none = torch.zeros(B, 1, dtype=torch.bool, device=dev); o = run(np.zeros((B, 1), int), np.tile(np.arange(P.shape[1]), (B, 1)), none)
        for k, v in o.items(): O[f"{k}|0"] = v.cpu().numpy().astype(np.float32)
        for n, r in NS:
            j = pick(B, n, r); o = run(j, Qs, torch.ones(B, n, dtype=torch.bool, device=dev))
            for k, v in o.items(): O[f"{k}|{n}|{r}|q"] = v.cpu().numpy().astype(np.float32)
            wr = np.roll(j, 1, 0); i = torch.arange(B, device=dev)[:, None]; mem = torch.as_tensor(j, device=dev); c = w.read(torch.cat([Z.roll(1, 0)[i, torch.as_tensor(wr, device=dev)].flatten(2), P.roll(1, 0)[i, torch.as_tensor(wr, device=dev)]], -1), torch.ones(B, n, dtype=torch.bool, device=dev)); a, b = w.f(Z[:, NA:, 0], P[:, NA:], c[:, None].expand(-1, Qs.shape[1], -1)); O[f"wrong|{n}|{r}|q"] = heads["ahead"](torch.cat([a, b, P[:, NA:]], -1))[..., 0].cpu().numpy()
            fold = np.arange(n) % 5; loc = {k: np.empty(v.shape[:1] + (n,) + v.shape[2:], np.float32) for k, v in o.items()}
            for h in range(5):
                o = run(j[:, fold != h], j[:, fold == h], torch.ones(B, int((fold != h).sum()), dtype=torch.bool, device=dev))
                for k, v in o.items(): loc[k][:, fold == h] = v.cpu().numpy()
            for k, v in loc.items(): O[f"{k}|{n}|{r}|l"] = v
    np.savez(f"{RUN}/look_{q}_{tag}.npz", **O); print("looked", q, tag)
