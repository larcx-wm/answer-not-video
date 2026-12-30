"""train.py <stage> <seed> [source]      one thread per job is enough; run.py starts them in the right order

eye      the world model's own eye, from pictures only, no labels
pixels   the direct rival's own eye, trained on the other sites' labels. It also learns to tell failed from held on the later pictures, because its memory has to
         read those too.
codes    codes of every picture of one split. source = z_<split> (the world model: its own eye and DINOv2) or x_<split> (the direct network's eye)
memory   the site memory and the forecast that uses it, on the fixed codes, no labels. source = nothing, or a or b for one half of the sites
direct   the direct network with a memory of labelled local attempts. source = own (its own eye), wm (the world model's code), both, hand (exact measurements), or
         wmf: exactly the same as wm, but the asked grab also comes with the world model's forecast. ownf: exactly the same as own, with that forecast.
head     turns the forecast into odds with the other sites' labels. The world model stays fixed.
autoeye  the rival "label the logs yourself" with an eye of its own, on the labels that start 0 of auto.py made. source = the split, and on the practice sites a fourth word: how many steps

wmf and head learn from forecasts for sites that the forecaster was not trained on (the half models). At new sites the average of all three is used.
Every network after the eyes is trained with each number of steps in LENGTHS, the same list for the world model's side and its rivals, and the version that does best on
the practice sites is kept. If that is the longest, one twice as long is tried too. MORE=1 tries only that one, on top of a finished memory stage. LAB=n uses the labels of only n of the other sites in the direct stage. STEPS=n replaces the list (for quick tests)."""
import os, sys, json, time, numpy as np, torch, torch.nn.functional as F
from nets import *

RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video"))
STEPS = dict(eye=5000, pixels=5000)
LENGTHS = dict(memory=(1000, 2000, 4000), direct=(400, 800, 1600), head=(400, 800, 1600))
VIEWS = 4
K, W, B = 200, 48, 256                                   # attempts that can be remembered, sites per step, attempts per step for the eyes
dev = device(); bce = F.binary_cross_entropy_with_logits
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
pictures = lambda q: np.load(f"{RUN}/{q}_img.npy", mmap_mode="r")
grab = lambda I, i, k: torch.from_numpy(I[i, k]).to(dev)   # I: attempts x 3 pictures
def lengths(stage, *best):
    """The numbers of steps to try. best: the Best of every network trained in this stage."""
    if "STEPS" in os.environ: yield int(os.environ["STEPS"]); return
    if "MORE" not in os.environ: yield from LENGTHS[stage]
    if any(b.at[0] == LENGTHS[stage][-1] for b in best): yield 2 * LENGTHS[stage][-1]


def in_a(seed, n):
    """Which of the n training sites are in half a."""
    a = np.zeros(n, bool); a[np.random.default_rng(11 + seed).permutation(n)[:n // 2]] = True; return a


def remember(n, some=None):
    """Which past attempts are in memory: a fixed number, or a random number (none, often few, often many)."""
    if some is None: r, u = torch.rand(2, n, device=dev); some = torch.where(r < .1, 0 * r, torch.where(r < .55, torch.exp(u * np.log(K + 1)), 1 + u * K))[:, None]
    return (torch.arange(K, device=dev)[None] < some).expand(n, K)


def codes_of(q, src, tag):
    """What a network sees: attempts x (before, after closing, end) x numbers. For the training sites there is a first axis with VIEWS versions."""
    if src == "hand": a = np.load(f"{RUN}/{q}.npz")["hand"][:, :, None]; return a[None] if q == "train" else a
    eyes = dict(own="x", wm="z", wmf="z", both="x z", ownf="x z")[src]; return np.concatenate([np.load(f"{RUN}/{c}_{q}_{tag}.npy") for c in eyes.split()], -1)


def load_world(tag):
    w = World().to(dev).eval(); q = torch.load(f"{RUN}/memory_{tag}.pt", map_location=dev); w.load_state_dict(q["w"]); return w.requires_grad_(False)


def forecast(w, z, p, keep):
    """The first K attempts are the memory, the rest are asked. Returns the forecast codes."""
    c = w.read(torch.cat([z[:, :K].flatten(2), p[:, :K]], -1), keep); return w.f(z[:, K:, 0], p[:, K:], c[:, None].expand(-1, z.shape[1] - K, -1))


class Forecaster:
    """The world model's forecasts for the stages that learn from them, both later pictures side by side."""
    def __init__(s, seed, n): s.full, s.halves, s.a = load_world(f"s{seed}"), [load_world(f"s{seed}{h}") for h in "ab"], torch.from_numpy(in_a(seed, n)).to(dev)
    def new(s, z, p, keep):
        with torch.no_grad(): return torch.cat(forecast(s.full, z, p, keep), -1)
    def unseen(s, i, z, p, keep):
        """i: the training site of every row. Each site is forecast by the half model that never saw it."""
        o = torch.empty(len(z), z.shape[1] - K, 2 * DW, device=dev)
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
            for w, r in zip(s.halves, (~s.a[i], s.a[i])):
                if r.any(): o[r] = torch.cat(forecast(w, z[r], p[r], keep[r]), -1).float()
        return o


def shifted(x, same=1):
    """A small shift. Every run of `same` pictures in a row moves together."""
    n = len(x) // same; x = x.float(); r = torch.arange(len(x), device=dev)[:, None, None]; at = lambda: (torch.arange(64, device=dev)[None] + torch.randint(-3, 4, (n, 1), device=dev)).clamp(0, 63).repeat_interleave(same, 0); return x[r, at()[:, :, None], at()[:, None]]
def coloured(x, same=1):
    """Other colours and another brightness."""
    n = len(x) // same; each = lambda a: a.repeat_interleave(same, 0); x = torch.gather(x.float(), 3, each(torch.rand(n, 3, device=dev).argsort(1))[:, None, None].expand(-1, 64, 64, -1))
    return (x * each(.7 + .6 * torch.rand(n, 1, 1, 3, device=dev)) + each(40 * torch.rand(n, 1, 1, 1, device=dev) - 20)).clamp(0, 255)


class Best:
    """Keeps the version that does best on the practice sites and says when it was found."""
    def __init__(s, path): s.v, s.at, s.path = 9e9, (0, 0), path
    def __call__(s, v, it, state):
        if v < s.v: s.v, s.at = v, it; torch.save(state(), s.path)


def shuffled(sites, z, *xs):
    """A batch of the given sites with their attempts in random order. The codes z hold several versions of every site (other colours and shift); one is drawn per site.
    The first thing returned says which sites were drawn."""
    v = torch.randint(len(z), (W,), device=dev)[:, None]; i = sites[torch.randint(len(sites), (W,), device=dev)]; j = torch.rand(W, z.shape[2], device=dev).argsort(1); return [i, z[v, i[:, None], j], *(x[i[:, None], j] for x in xs)]


def eye(n):
    """The world model's eye (LeJEPA style): two versions of a picture in other colours must get the same code, and the codes must be spread evenly. No labels.
    The forecast is learned afterwards on the fixed codes. Learning both together made the eye drop whatever is hard to forecast, and that was how the grab ended."""
    I = pictures("train").reshape(-1, 3, 64, 64, 3); V = np.array(pictures("practice")[:, :NV:12]).reshape(-1, 64, 64, 3); e = Eye().to(dev); ps, o, sch = adam(e.parameters(), 1e-3, n)
    for it in range(1, n + 1):
        x = shifted(torch.from_numpy(I[np.random.randint(len(I), size=B // 2)]).to(dev).flatten(0, 1), 3); a, b = e(torch.cat([coloured(x), coloured(x)])).chunk(2); step(F.mse_loss(a, b) + .025 * (sigreg(a) + sigreg(b)), ps, o, sch)
        if it % 500 == 0 or it == n:
            e.eval(); q = torch.from_numpy(V).to(dev)
            with torch.no_grad(): u, w = torch.cat([e(coloured(k)) for k in q.split(500)]), torch.cat([e(coloured(k)) for k in q.split(500)])
            e.train(); log(it, f"two versions differ by {F.mse_loss(a, b).item():.4f} in training, {F.mse_loss(u, w).item():.4f} on practice sites, spread {u.std(0).mean().item():.2f}"); torch.save(e.state_dict(), f"{RUN}/eye_{tag}.pt")


def pixels(n):
    I = pictures("train").reshape(-1, 3, 64, 64, 3); V = np.array(pictures("practice")[:, :NV:5, 0]).reshape(-1, 64, 64, 3); p, y, pv, yv = P.flatten(0, 1), Y.flatten(), PV[:, ::5].flatten(0, 1), YV[:, ::5].flatten()
    e, f, g = Eye().to(dev), Trunk(DZ, 1, 0).to(dev), nn.Linear(DZ, 2).to(dev); ps, o, sch = adam([*e.parameters(), *f.parameters(), *g.parameters()], 1e-3, n); o.param_groups[0]["weight_decay"] = .05; none = lambda k: torch.zeros(k, 0, device=dev); best = Best(f"{RUN}/pixels_{tag}.pt")
    for it in range(1, n + 1):                             # 768 pictures a step, like the world model's eye: 512 before the grab, 256 after it
        i, k = np.random.randint(len(I), size=2 * B), np.random.randint(len(I), size=B); h = np.arange(B) % 2; z = e(coloured(shifted(torch.cat([grab(I, i, 0), grab(I, k, 1 + h)]))))
        loss = bce(f(z[:2 * B], p[i], none(2 * B))[:, 0], y[i]) + .5 * bce(g(z[2 * B:])[np.arange(B), h], y[k]); step(loss, ps, o, sch)
        if it % 250 == 0 or it == n:
            e.eval(); f.eval(); odds = lambda J, q: torch.cat([f(e(torch.from_numpy(a).to(dev)), b, none(len(b)))[:, 0] for a, b in zip(np.array_split(J, 8), q.tensor_split(8))]).sigmoid()
            with torch.no_grad(): v = ((odds(V, pv) - yv) ** 2).mean().item()
            best(v, it, lambda: dict(eye=e.state_dict(), f=f.state_dict()))
            if it % 500 == 0 or it == n:
                j = np.arange(0, len(I), 38)
                with torch.no_grad(): t = ((odds(I[j, 0], p[j]) - y[j]) ** 2).mean().item()
                log(it, f"Brier on training pictures {t:.4f}, on practice sites {v:.4f} (best {best.v:.4f} at {best.at})")
            e.train(); f.train()


def memory():
    Z, ZV = T(codes_of("train", "wm", tag)), T(codes_of("practice", "wm", tag)[:, :NV]); sites = torch.from_numpy(np.flatnonzero(half_of(src)) if src else np.arange(len(Y))).to(dev); best = Best(f"{RUN}/memory_{tag}{src}.pt")
    def missed(w, z, p, k):
        with torch.no_grad(): a, b = forecast(w, z, p, remember(len(z), k)); return F.mse_loss(a, z[:, K:, 1]).item(), F.mse_loss(b, z[:, K:, 2]).item()
    if "MORE" in os.environ: w = load_world(f"{tag}{src}"); best.v, best.at = sum(sum(missed(w, ZV, PV, k)) for k in (50, 200)), (LENGTHS["memory"][-1], 0); log(0, f"starts from the saved one, {best.v:.4f}")
    for n in lengths("memory", best):
        again(n); w = World().to(dev); again(n + 1); ps, o, sch = adam(w.parameters(), 6e-4, n)
        for it in range(1, n + 1):
            _, z, p = shuffled(sites, Z, P); a, b = forecast(w, z, p, remember(W)); step(F.mse_loss(a, z[:, K:, 1]) + F.mse_loss(b, z[:, K:, 2]), ps, o, sch)
            if it % 200 == 0 or it == n:
                r = [missed(w, ZV, PV, k) for k in (0, 50, 200)]; best(sum(r[1]) + sum(r[2]), (n, it), lambda: dict(w=w.state_dict()))
                if it % (n // 2) == 0: tr = missed(w, Z[0, sites[::8]], P[sites[::8]], 50); log(it, "of", n, "practice sites, missed after closing / at the end with 0, 50, 200 past attempts:", *("%.3f/%.3f" % x for x in r), "| training sites with 50: %.3f/%.3f" % tr, f"| best {best.v:.4f} at {best.at}")


def direct():
    Z, ZV = T(codes_of("train", src, tag)), T(codes_of("practice", src, tag)[:, :NV]); ST = len(Y); lab = int(os.environ.get("LAB", ST)); name = f"{src}_{tag}" + (f"_L{lab}" if lab < ST else ""); layers = int(os.environ.get("LAYERS", 3)); fc = Forecaster(seed, ST) if src in ("wmf", "ownf") else None; f0 = DZ if src == "ownf" else 0                  # ownf carries both codes: the network sees the first, the forecaster the second
    see = slice(0, DZ) if src == "ownf" else slice(None)
    q = np.random.default_rng(5 + seed).permutation(ST)[:lab]; q = torch.from_numpy(np.sort(q)).to(dev); best = Best(f"{RUN}/direct_{name}.pt")
    m, s = Z[:, q].mean((0, 1, 2)), Z[:, q].std((0, 1, 2)) + 1e-3; am, sd = (m[1:, f0:].flatten(), s[1:, f0:].flatten()) if fc else (None, None); m, s = m[:, see], s[:, see]
    for n in lengths("direct", best):
        again(n); d = Direct(m.shape[-1], src != "hand", 2 * DW if fc else 0, layers).to(dev); again(n + 1); ps, o, sch = adam(d.parameters(), 5e-4, n)                                                   # the same random numbers for every source, so wm and wmf, and own and ownf, see the same batches
        for g in o.param_groups: g["weight_decay"] = .03
        def ask(z, p, y, keep, i=None):
            more = None if fc is None else ((fc.new(z[..., f0:], p, keep) if i is None else fc.unseen(i, z[..., f0:], p, keep)) - am) / sd; zn = (z[..., see] - m) / s; return d(zn[:, K:, 0], p[:, K:], zn[:, :K], p[:, :K], y[:, :K], keep, more)
        for it in range(1, n + 1):
            i, zb, pb, yb = shuffled(q, Z, P, Y); step(bce(ask(zb, pb, yb, remember(W), i), yb[:, K:]), ps, o, sch)
            if it % 100 == 0 or it == n:
                d.eval()
                with torch.no_grad(): r = [((ask(ZV, PV, YV, remember(len(ZV), k)).sigmoid() - YV[:, K:]) ** 2).mean().item() for k in (0, 50, 200)]
                d.train(); best(r[1] + r[2], (n, it), lambda: dict(d=d.state_dict(), m=m, s=s, am=am, sd=sd, layers=layers))
                if it % (n // 2) == 0: log(name, it, "of", n, "practice sites, Brier with 0, 50, 200 past attempts:", *("%.4f" % x for x in r), f"| best sum {best.v:.4f} at {best.at}")


def head():
    Z, ZV = T(codes_of("train", "wm", tag)), T(codes_of("practice", "wm", tag)[:, :NV]); fc = Forecaster(seed, len(Y)); every = torch.arange(len(Y), device=dev); best = {k: Best(f"{RUN}/head_{k}_{tag}.pt") for k in READERS}
    def feats(z, p, keep, i=None): x = torch.cat([fc.new(z, p, keep) if i is None else fc.unseen(i, z, p, keep), p[:, K:]], -1); return dict(ahead=x, all=torch.cat([x, z[:, K:, 0]], -1))
    for n in lengths("head", *best.values()):
        again(n); H = {k: reader(d).to(dev) for k, d in READERS.items()}; O = {k: adam(h.parameters(), 1e-3, n) for k, h in H.items()}
        for _, o, _ in O.values(): o.param_groups[0]["weight_decay"] = .03
        for it in range(1, n + 1):
            i, z, p, y = shuffled(every, Z, P, Y); x = feats(z, p, remember(W), i)
            for k, h in H.items(): step(bce(h(x[k])[..., 0], y[:, K:]), *O[k])
            if it % 100 == 0 or it == n:
                xs = [feats(ZV, PV, remember(len(ZV), k)) for k in (0, 50, 200)]
                for k, h in H.items():
                    h.eval()
                    with torch.no_grad(): r = [((h(x[k])[..., 0].sigmoid() - YV[:, K:]) ** 2).mean().item() for x in xs]
                    h.train(); best[k](r[1] + r[2], (n, it), h.state_dict)
                    if it == n: log(k, it, "of", n, "practice sites, Brier with 0, 50, 200 past attempts:", *("%.4f" % v for v in r), f"| best sum {best[k].v:.4f} at {best[k].at}")


def dino_codes(q):
    """The 64 strongest directions of the DINOv2 features, scaled with the training sites. No labels."""
    D = np.load(f"{RUN}/dino_all_{q}.npy", mmap_mode="r"); f = f"{RUN}/dino_pca.npz"
    if not os.path.exists(f):
        X = np.load(f"{RUN}/dino_all_train.npy", mmap_mode="r")[0, :, ::8].reshape(-1, 768).astype(np.float64); m = X.mean(0); e, V = np.linalg.eigh(np.cov((X - m).T)); np.savez(f"{RUN}/dino_pca.{os.getpid()}.npz", m=m, V=V[:, ::-1][:, :DZ] / np.sqrt(e[::-1][:DZ]), kept=e[::-1][:DZ].sum() / e.sum()); os.replace(f"{RUN}/dino_pca.{os.getpid()}.npz", f)
    a = np.load(f); return np.concatenate([((x.reshape(-1, 768) - a["m"]) @ a["V"]).astype(np.float32) for x in np.array_split(D.reshape(-1, 768), 64)]).reshape(*D.shape[:-1], DZ)


def codes(src):
    name, q = src.split("_"); s = torch.load(f"{RUN}/{'eye' if name == 'z' else 'pixels'}_{tag}.pt", map_location=dev); e = Eye().to(dev).eval(); e.load_state_dict(s.get("eye", s)); views = VIEWS if q == "train" else 1; o = [];
    with torch.no_grad():
        for v in range(views):                             # version 0 is the real picture; the others change a whole site at once, as if it were another site
            o.append(np.stack([torch.cat([e(b) for b in (lambda x: coloured(shifted(x, len(x)), len(x)) if v else x)(torch.from_numpy(np.array(site).reshape(-1, 64, 64, 3)).to(dev)).split(600)]).view(-1, 3, DZ).cpu().numpy() for site in pictures(q)]))
    o = np.stack(o)
    if name == "z": d = dino_codes(q); o = np.concatenate([o, d[np.arange(views) % len(d)] if q == "train" else d[None]], -1)
    np.save(f"{RUN}/{name}_{q}_{tag}.npy", o if q == "train" else o[0]); log(src, "saved", o.shape)


def autoeye(n, last):
    """Picture before the grab + plan -> failed or not, for the labels that auto.py guessed from local attempts. One output per scored site, question and pick. n steps, stopped after step `last`."""
    G = np.load(f"{RUN}/auto_labels_{src}.npy", mmap_mode="r"); G = G.reshape(len(G), -1); I = pictures("train").reshape(-1, 3, 64, 64, 3); p = P.flatten(0, 1); D = np.load(f"{RUN}/{src}.npz"); Q, PQ = pictures(src), plan_in(T(D["plan"])); e, f = Eye().to(dev), Trunk(DZ, G.shape[1], 0).to(dev); ps, o, sch = adam([*e.parameters(), *f.parameters()], 1e-3, n); o.param_groups[0]["weight_decay"] = .05; none = lambda k: torch.zeros(k, 0, device=dev)
    keep = []; at = [n * k // 7 for k in range(1, 8)]
    for it in range(1, last + 1):
        i = np.random.randint(len(I), size=2 * B); z = e(coloured(shifted(grab(I, i, 0)))); step(bce(f(z, p[i], none(2 * B)), T(G[np.sort(i)])[torch.from_numpy(np.argsort(np.argsort(i))).to(dev)]), ps, o, sch)
        if it in at:
            e.eval(); f.eval()
            with torch.no_grad(): keep.append(np.stack([f(e(torch.from_numpy(np.array(Q[s, :, 0])).to(dev)), PQ[s], none(PQ.shape[1])).view(PQ.shape[1], 2, -1, len(Q))[..., s].cpu().numpy() for s in range(len(Q))]))
            e.train(); f.train(); log(it, "of", n)
    np.savez(f"{RUN}/autoeye_{src}_{tag}_{n}.npz", at=np.array(at[:len(keep)]), odds=np.stack(keep).astype(np.float32))                                 # moments x sites x attempts x questions x picks


def half_of(h): a = in_a(seed, len(Y)); return a if h == "a" else ~a
def again(n): torch.manual_seed(100000 * (seed + 1) + n); np.random.seed(100000 * (seed + 1) + n)


if __name__ == "__main__":
    stage = sys.argv[1]; src = sys.argv[3] if len(sys.argv) > 3 else ""; seed = int(sys.argv[2]); tag = f"s{seed}"; t0 = time.time(); log = lambda *a: print(f"[{stage} {tag} {src}] {time.time() - t0:5.0f}s", *a, flush=True); again(10 * ["eye", "memory", "pixels", "direct", "head", "codes", "autoeye"].index(stage) )
    if stage == "codes": codes(src); sys.exit()
    D, V = np.load(f"{RUN}/train.npz"), np.load(f"{RUN}/practice.npz"); NV = int(V["NA"]); P, Y, PV, YV = plan_in(T(D["plan"])), T(D["fail"]), plan_in(T(V["plan"][:, :NV])), T(V["fail"])
    if stage in STEPS: dict(eye=eye, pixels=pixels)[stage](int(os.environ.get("STEPS", STEPS[stage])))
    elif stage == "autoeye": autoeye(*[int(sys.argv[4])] * 2) if src == "practice" else autoeye(*json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "choices_auto_own.json")))["stop"])      # new sites: the length and the moment chosen on the practice sites
    else: dict(memory=memory, direct=direct, head=head)[stage]()
