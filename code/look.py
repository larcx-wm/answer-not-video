"""look.py <split> <seed>      runs the trained networks once on a split and stores what the methods need. No scoring here.
For 50, 100 and 250 local attempts and three random picks of them (one for 250): the odds for the scored grabs with all n in memory ("q"), and for the n local
attempts themselves with the other four fifths in memory ("l"), so that no attempt is judged by a network that has already seen how it ended."""
import os, sys, numpy as np, torch
from nets import *
from train import load_world
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); dev = device()
NS = [(50, 0), (50, 1), (50, 2), (100, 0), (100, 1), (100, 2), (250, 0)]; NA = 250
def pick(S, n, r): g = np.random.default_rng(9000 + r); return np.stack([g.permutation(NA)[:n] for _ in range(S)])


class Looker:
    def __init__(s, q, seed):
        tag = f"s{seed}"; D = np.load(f"{RUN}/{q}.npz"); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev); L = lambda f: torch.load(f"{RUN}/{f}.pt", map_location=dev); C = lambda c: T(np.load(f"{RUN}/{c}_{q}_{tag}.npy"))
        s.P, s.Y = plan_in(T(D["plan"])), T(D["fail"]); s.S, s.N = s.P.shape[:2]; s.Z, s.X = C("z"), C("x"); s.rows = torch.arange(s.S, device=dev)[:, None]
        s.ws = [load_world(tag + h) for h in ("", "a", "b")]; s.heads = {}                         # the world model trained on all sites, and the two trained on one half each
        for k, d in READERS.items(): s.heads[k] = reader(d).to(dev).eval(); s.heads[k].load_state_dict(L(f"head_{k}_{tag}"))
        s.px = Trunk(DZ, 1, 0).to(dev).eval(); s.px.load_state_dict(L(f"pixels_{tag}")["f"]); s.nets = {}
        for k, V in dict(own=s.X, wm=s.Z, both=torch.cat([s.X, s.Z], -1), hand=T(D["hand"])[:, :, None], wmf=s.Z, ownf=s.X).items():
            c = L(f"direct_{k}_{tag}"); d = Direct(V.shape[-1], k != "hand", 2 * DW if k in FUSED else 0, c["layers"]).to(dev).eval(); d.load_state_dict(c["d"]); s.nets[k] = (d, (V - c["m"]) / c["s"], c["am"], c["sd"])

    def ahead(s, mem, ask, keep, roll=0, use=None):
        """Forecast codes of the asked grabs, averaged over the world models in use, and the site code of the full one. roll=1 gives every site the attempts of another site."""
        Z, P = s.Z.roll(roll, 0), s.P.roll(roll, 0); t = torch.cat([Z[s.rows, mem].flatten(2), P[s.rows, mem]], -1); c = [w.read(t, keep) for w in s.ws]
        return sum(torch.cat(s.ws[i].f(s.Z[s.rows, ask][:, :, 0], s.P[s.rows, ask], c[i][:, None].expand(-1, ask.shape[1], -1)), -1) for i in use or USE) / len(use or USE), c[0]

    def miss(s, mem):
        """The average miss of the forecast at a site, seen on the remembered attempts without any label. Each of them is forecast from the others (five folds).
        Pulled towards zero as if ten more attempts had shown no miss."""
        n = mem.shape[1]; fold = torch.arange(n, device=dev) % 5; m = 0
        for h in range(5): i, j = mem[:, fold != h], mem[:, fold == h]; m = m + (s.Z[s.rows, j][:, :, 1:].flatten(2) - s.ahead(i, j, torch.ones(i.shape, dtype=torch.bool, device=dev))[0]).sum(1)
        return (m / (n + 10))[:, None]

    def ask(s, mem, ask, keep):
        mem, ask = (torch.as_tensor(a, device=dev) for a in (mem, ask)); at = lambda V, j: V[s.rows, j]; q = ask.shape[1]; z0, p = at(s.Z, ask)[:, :, 0], at(s.P, ask); a, c = s.ahead(mem, ask, keep); x = torch.cat([a, p], -1)
        o = dict(ahead=a, site=c[:, None].expand(-1, q, -1), head_ahead=s.heads["ahead"](x)[..., 0], head_all=s.heads["all"](torch.cat([x, z0], -1))[..., 0])
        for k, (d, V, am, sd) in s.nets.items(): o["direct_" + k] = d(at(V, ask)[:, :, 0], p, at(V, mem), at(s.P, mem), at(s.Y, mem), keep, (a - am) / sd if k in FUSED else None)
        return {k: v.cpu().numpy() for k, v in o.items()}


USE = (0, 1, 2); FUSED = ("wmf", "ownf")                                                              # which of the three world models forecast: 0 all sites, 1 and 2 one half each. Chosen by the size of the miss on practice sites. FUSED: networks that also get the forecast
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
            J = torch.as_tensor(j, device=dev); a, _ = s.ahead(J.roll(1, 0), torch.as_tensor(scored, device=dev), full(n), roll=1); O[f"wrong|{n}|{r}|q"] = s.heads["ahead"](torch.cat([a, s.P[:, NA:]], -1))[..., 0].cpu().numpy(); fix = s.miss(J); O[f"miss|{n}|{r}"] = fix.cpu().numpy()
            if q == "practice" and n < NA:                                                                         # attempts that are not in memory. How far off is the forecast, with which world models, and does taking off the average miss help? No labels are used
                rest = torch.as_tensor(np.stack([np.setdiff1d(np.arange(NA), a) for a in j]), device=dev); t = s.Z[s.rows, rest][:, :, 1:].flatten(2); f = {u: s.ahead(J, rest, full(n), use=u)[0] for u in ((0,), (1, 2), (0, 1, 2))}; m = lambda a: ((a - t) ** 2).mean().item()
                print(n, r, "missed by the full model %.4f, the two halves %.4f, all three %.4f |" % tuple(map(m, f.values())), "in use, with the average miss taken off: %.4f" % m(f[USE] + fix), flush=True); O[f"rest|{n}|{r}"] = f[USE].cpu().numpy()
    np.savez(f"{RUN}/look_{q}_s{seed}.npz", **O); print("looked", q, seed)
