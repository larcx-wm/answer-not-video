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
        tag = f"s{seed}"; D = np.load(f"{RUN}/{q}.npz"); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev); L = lambda f: torch.load(f"{RUN}/{f}.pt", map_location=dev); X = lambda c: T(np.load(f"{RUN}/{c}_{q}_{tag}.npy"))
        s.P, s.Y = plan_in(T(D["plan"])), T(D["fail"]); s.S, s.N = s.P.shape[:2]; s.Z = X("z"); s.rows = torch.arange(s.S, device=dev)[:, None]; x = dict(xa=X("xa"), xb=X("xb"))
        s.w = World().to(dev).eval(); s.w.load_state_dict(L(f"memory_{tag}")["w"]); s.heads = {}
        for k, d in READERS.items(): s.heads[k] = reader(d).to(dev).eval(); s.heads[k].load_state_dict(L(f"head_{k}_{tag}"))
        s.px = []; s.nets = {}
        for h in "ab": f = Trunk(DZ, 1, 0).to(dev).eval(); f.load_state_dict(L(f"pixels_{tag}{h}")["f"]); s.px.append((f, x["x" + h]))
        for k, V in dict(ownxa=x["xa"], ownxb=x["xb"], wm=s.Z, bothxa=torch.cat([x["xa"], s.Z], -1), bothxb=torch.cat([x["xb"], s.Z], -1), hand=T(D["hand"])[:, :, None], wmf=s.Z).items():
            c = L(f"direct_{k}_{tag}"); d = Direct(V.shape[-1], k != "hand", 2 * DW if k == "wmf" else 0, c["layers"]).to(dev).eval(); d.load_state_dict(c["d"]); s.nets[k] = (d, (V - c["m"]) / c["s"], c["am"], c["sd"])

    def site_code(s, mem, keep, roll=0):
        """The world model's memory of these attempts. roll=1 gives every site the attempts of another site."""
        Z, P = s.Z.roll(roll, 0), s.P.roll(roll, 0); return s.w.read(torch.cat([Z[s.rows, mem].flatten(2), P[s.rows, mem]], -1), keep)

    def ahead(s, mem, ask, keep, fix=True, roll=0):
        """Forecast codes of the asked grabs. fix: take off the average miss at the site, seen on the remembered attempts themselves without any label. Each of those is
        forecast from the others (five folds). The correction is pulled towards zero as if ten more attempts had shown no miss."""
        c = s.site_code(mem, keep, roll); a = torch.cat(s.w.f(s.Z[s.rows, ask][:, :, 0], s.P[s.rows, ask], c[:, None].expand(-1, ask.shape[1], -1)), -1)
        if not fix or not keep.all(): return a, c
        n = mem.shape[1]; fold = torch.arange(n, device=dev) % 5; Z = s.Z.roll(roll, 0); P = s.P.roll(roll, 0); miss = 0
        for h in range(5):
            m, j = mem[:, fold != h], mem[:, fold == h]; cc = s.site_code(m, keep[:, fold != h], roll); b = torch.cat(s.w.f(Z[s.rows, j][:, :, 0], P[s.rows, j], cc[:, None].expand(-1, j.shape[1], -1)), -1); miss = miss + (Z[s.rows, j][:, :, 1:].flatten(2) - b).sum(1)
        return a + (miss / (n + 10))[:, None], c

    def ask(s, mem, ask, keep):
        mem, ask = (torch.as_tensor(a, device=dev) for a in (mem, ask)); at = lambda V, j: V[s.rows, j]; q = ask.shape[1]; z0, p = at(s.Z, ask)[:, :, 0], at(s.P, ask); a, c = s.ahead(mem, ask, keep, FIX); x = torch.cat([a, p], -1)
        o = dict(ahead=a, site=c[:, None].expand(-1, q, -1), head_ahead=s.heads["ahead"](x)[..., 0], head_all=s.heads["all"](torch.cat([x, z0], -1))[..., 0])
        for k, (d, V, am, sd) in s.nets.items(): o["direct_" + k] = d(at(V, ask)[:, :, 0], p, at(V, mem), at(s.P, mem), at(s.Y, mem), keep, (a - am) / sd if k == "wmf" else None)
        for k in ("own", "both"): o[f"direct_{k}"] = (o.pop(f"direct_{k}xa") + o.pop(f"direct_{k}xb")) / 2                                                                    # the two halves
        return {k: v.cpu().numpy() for k, v in o.items()}


FIX = os.environ.get("FIX", "1") == "1"
if __name__ == "__main__":
    q, seed = sys.argv[1], int(sys.argv[2]); s = Looker(q, seed); full = lambda n: torch.ones(s.S, n, dtype=torch.bool, device=dev); scored = np.tile(np.arange(NA, s.N), (s.S, 1)); O = {}
    with torch.no_grad():
        O["pixels"] = sum(f(x[:, :, 0], s.P, s.P.new_zeros(s.S, s.N, 0))[..., 0] for f, x in s.px).cpu().numpy() / 2; every = np.tile(np.arange(s.N), (s.S, 1))
        for k, v in s.ask(np.zeros((s.S, 1), int), every, ~full(1)).items(): O[f"{k}|0"] = v                       # nothing remembered
        for n, r in NS:
            j = pick(s.S, n, r); fold = np.arange(n) % 5; o = s.ask(j, scored, full(n)); O |= {f"{k}|{n}|{r}|q": v for k, v in o.items()}; loc = {k: np.empty((s.S, n, *v.shape[2:]), np.float32) for k, v in o.items()}
            for h in range(5):
                for k, v in s.ask(j[:, fold != h], j[:, fold == h], full(int((fold != h).sum()))).items(): loc[k][:, fold == h] = v
            O |= {f"{k}|{n}|{r}|l": v for k, v in loc.items()}
            a, _ = s.ahead(torch.as_tensor(np.roll(j, 1, 0), device=dev), torch.as_tensor(scored, device=dev), full(n), FIX, roll=1); O[f"wrong|{n}|{r}|q"] = s.heads["ahead"](torch.cat([a, s.P[:, NA:]], -1))[..., 0].cpu().numpy()
            if q == "practice":                                                                                    # does taking off the average miss help? judged on practice attempts that are not in memory, without labels
                rest = torch.as_tensor(np.stack([np.setdiff1d(np.arange(NA), a)[:NA - n] for a in j]) if n < NA else np.zeros((s.S, 0), int), device=dev)
                if n < NA: t = s.Z[s.rows, rest][:, :, 1:].flatten(2); y, z = (s.ahead(torch.as_tensor(j, device=dev), rest, full(n), x)[0] for x in (True, False)); print(n, r, "forecast missed, with and without taking off the site's average miss: %.4f %.4f" % (((y - t) ** 2).mean().item(), ((z - t) ** 2).mean().item()), flush=True); O[f"rest|{n}|{r}"] = (y if FIX else z).cpu().numpy()
    np.savez(f"{RUN}/look_{q}_s{seed}.npz", **O); print("looked", q, seed)
