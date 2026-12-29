"""look.py <split> <seed>      runs the trained networks once on a split and stores what the methods need. No scoring here.
For 50, 100 and 250 local attempts and three random picks of them (one for 250): the odds for the scored grabs with all n in memory ("q"), and for the n local
attempts themselves with the other four fifths in memory ("l"), so that no attempt is judged by a network that has already seen how it ended."""
import os, sys, numpy as np, torch
from nets import *
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); dev = device()
NS = [(50, 0), (50, 1), (50, 2), (100, 0), (100, 1), (100, 2), (250, 0)]; NA = 250
def pick(S, n, r): g = np.random.default_rng(9000 + r); return np.stack([g.permutation(NA)[:n] for _ in range(S)])


class Looker:
    def __init__(s, q, seed):
        tag = f"s{seed}"; D = np.load(f"{RUN}/{q}.npz"); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev); L = lambda f: torch.load(f"{RUN}/{f}_{tag}.pt", map_location=dev)
        s.P, s.Y = plan_in(T(D["plan"])), T(D["fail"]); s.S, s.N = s.P.shape[:2]; s.Z, s.X = (T(np.load(f"{RUN}/{c}_{q}_{tag}.npy")) for c in "zx"); s.rows = torch.arange(s.S, device=dev)[:, None]
        s.w = World().to(dev).eval(); m = L("memory"); s.w.read.load_state_dict(m["read"]); s.w.f.load_state_dict(m["f"]); s.heads = {}
        for k, d in READERS.items(): s.heads[k] = reader(d).to(dev).eval(); s.heads[k].load_state_dict(L(f"head_{k}"))
        s.px = Trunk(DZ, 1, 0).to(dev).eval(); s.px.load_state_dict(L("pixels")["f"]); s.nets = {}
        for k, V in dict(own=s.X, wm=s.Z, both=torch.cat([s.X, s.Z], -1), hand=T(D["hand"])[:, :, None], wmf=s.Z).items():
            c = L(f"direct_{k}"); d = Direct(V.shape[-1], k != "hand", 2 * DZ if k == "wmf" else 0, c["layers"]).to(dev).eval(); d.load_state_dict(c["d"]); s.nets[k] = (d, (V - c["m"]) / c["s"], c["am"], c["sd"])

    def site_code(s, mem, keep, roll=0):
        """The world model's memory of these attempts. roll=1 gives every site the attempts of another site."""
        Z, P = s.Z.roll(roll, 0), s.P.roll(roll, 0); return s.w.read(torch.cat([Z[s.rows, mem].flatten(2), P[s.rows, mem]], -1), keep)

    def ask(s, mem, ask, keep):
        mem, ask = (torch.as_tensor(a, device=dev) for a in (mem, ask)); at = lambda V, j: V[s.rows, j]; q = ask.shape[1]; c = s.site_code(mem, keep)[:, None].expand(-1, q, -1); z0, p = at(s.Z, ask)[:, :, 0], at(s.P, ask); a, b = s.w.f(z0, p, c); x = torch.cat([a, b, p], -1)
        o = dict(ahead=torch.cat([a, b], -1), site=c, head_ahead=s.heads["ahead"](x)[..., 0], head_all=s.heads["all"](torch.cat([x, z0, c], -1))[..., 0])
        for k, (d, V, am, sd) in s.nets.items(): o["direct_" + k] = d(at(V, ask)[:, :, 0], p, at(V, mem), at(s.P, mem), at(s.Y, mem), keep, (torch.cat([a, b], -1) - am) / sd if k == "wmf" else None)
        return {k: v.cpu().numpy() for k, v in o.items()}


if __name__ == "__main__":
    q, seed = sys.argv[1], int(sys.argv[2]); s = Looker(q, seed); full = lambda n: torch.ones(s.S, n, dtype=torch.bool, device=dev); scored = np.tile(np.arange(NA, s.N), (s.S, 1)); O = {}
    with torch.no_grad():
        O["pixels"] = s.px(s.X[:, :, 0], s.P, s.P.new_zeros(s.S, s.N, 0))[..., 0].cpu().numpy(); every = np.tile(np.arange(s.N), (s.S, 1))
        for k, v in s.ask(np.zeros((s.S, 1), int), every, ~full(1)).items(): O[f"{k}|0"] = v                       # nothing remembered
        for n, r in NS:
            j = pick(s.S, n, r); fold = np.arange(n) % 5; o = s.ask(j, scored, full(n)); O |= {f"{k}|{n}|{r}|q": v for k, v in o.items()}; loc = {k: np.empty((s.S, n, *v.shape[2:]), np.float32) for k, v in o.items()}
            for h in range(5):
                for k, v in s.ask(j[:, fold != h], j[:, fold == h], full(int((fold != h).sum()))).items(): loc[k][:, fold == h] = v
            O |= {f"{k}|{n}|{r}|l": v for k, v in loc.items()}
            c = s.site_code(torch.as_tensor(np.roll(j, 1, 0), device=dev), full(n), roll=1)[:, None].expand(-1, scored.shape[1], -1); a, b = s.w.f(s.Z[:, NA:, 0], s.P[:, NA:], c); O[f"wrong|{n}|{r}|q"] = s.heads["ahead"](torch.cat([a, b, s.P[:, NA:]], -1))[..., 0].cpu().numpy()
    np.savez(f"{RUN}/look_{q}_s{seed}.npz", **O); print("looked", q, seed)
