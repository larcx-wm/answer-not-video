"""train.py <stage> <seed> [source]      one thread per job is enough; run.py starts them in the right order

eye      world model without memory, from pictures and plans only, no labels
memory   the site memory and the forecast that uses it, on the fixed codes, no labels
pixels   the direct rival's own eye, trained on the other sites' labels. It also learns to tell failed from held on the later pictures,
         because its memory has to read those too.
direct   the direct network with a memory of labelled local attempts. source = own (its own eye), wm (the world model's eye), both,
         hand (exact measurements), or wmf: exactly the same as wm, but the asked grab also comes with the world model's forecast.
head     turns the forecast into odds with the other sites' labels. The world model stays fixed.
codes    codes of every picture of one split. source = z_<split> (the world model's eye) or x_<split> (the direct network's own eye)

Every network keeps its best version on the practice sites. The world model and the direct network get the same number of steps.
LAB=n uses the labels of only n of the other sites in the direct stage."""
import os, sys, time, numpy as np, torch, torch.nn.functional as F
from nets import *

RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video"))
STEPS = dict(eye=5000, pixels=5000, memory=4000, direct=4000, head=2000)
SOURCES = ("own", "wm", "both", "hand", "wmf")
VIEWS = 4
K, W, B = 200, 48, 256                                   # attempts that can be remembered, sites per step, attempts per step for the eyes
dev = device(); bce = F.binary_cross_entropy_with_logits
T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
pictures = lambda q: np.load(f"{RUN}/{q}_img.npy", mmap_mode="r")
grab = lambda I, i, k: torch.from_numpy(I[i, k]).to(dev)   # I: attempts x 3 pictures


def remember(n, some=None):
    """Which past attempts are in memory: a fixed number, or a random number that is often small."""
    if some is None: r = torch.rand(n, device=dev); some = torch.where(r < .1, 0 * r, torch.exp(torch.rand(n, device=dev) * np.log(K + 1)))[:, None]
    return (torch.arange(K, device=dev)[None] < some).expand(n, K)


def codes_of(q, src):
    """What a direct network sees: attempts x (before, after closing, end) x numbers. For the training sites there is a first axis with VIEWS versions."""
    if src == "hand": a = np.load(f"{RUN}/{q}.npz")["hand"][:, :, None]; return a[None] if q == "train" else a
    return np.concatenate([np.load(f"{RUN}/{c}_{q}_{tag}.npy") for c in dict(own="x", wm="z", wmf="z", both="xz")[src]], -1)


def load_world():
    w = World().to(dev).eval(); q = torch.load(f"{RUN}/memory_{tag}.pt", map_location=dev); w.read.load_state_dict(q["read"]); w.f.load_state_dict(q["f"]); return w.requires_grad_(False)


def forecast(w, z, p, keep):
    """The first K attempts are the memory, the rest are asked. Returns the forecast codes and the site code."""
    c = w.read(torch.cat([z[:, :K].flatten(2), p[:, :K]], -1), keep); return *w.f(z[:, K:, 0], p[:, K:], c[:, None].expand(-1, z.shape[1] - K, -1)), c


def vary(x, same=1):
    """Other colours, another brightness and a small shift. Every run of `same` pictures in a row gets the same change.
    Without this both eyes learned the training pictures by heart, and with them how those grabs ended."""
    n = len(x) // same; x = x.float(); r = torch.arange(len(x), device=dev)[:, None, None]; each = lambda a: a.repeat_interleave(same, 0); at = lambda: each(torch.arange(64, device=dev)[None] + torch.randint(-3, 4, (n, 1), device=dev)).clamp(0, 63)
    x = x[r, at()[:, :, None], at()[:, None]]; x = torch.gather(x, 3, each(torch.rand(n, 3, device=dev).argsort(1))[:, None, None].expand(-1, 64, 64, -1))
    return (x * each(.7 + .6 * torch.rand(n, 1, 1, 3, device=dev)) + each(40 * torch.rand(n, 1, 1, 1, device=dev) - 20)).clamp(0, 255)


class Best:
    """Keeps the version that does best on the practice sites and says when it was found."""
    def __init__(s, path): s.v, s.at, s.path = 9e9, 0, path
    def __call__(s, v, it, state):
        if v < s.v: s.v, s.at = v, it; torch.save(state(), s.path)


def shuffled(*xs):
    """A batch of sites with their attempts in random order. Codes come first and hold several versions of every site (other colours and shift); one is drawn per site."""
    v = torch.randint(len(xs[0]), (W,), device=dev)[:, None]; i = torch.randint(len(xs[1]), (W,), device=dev)[:, None]; j = torch.rand(W, xs[1].shape[1], device=dev).argsort(1); return [xs[0][v, i, j], *(x[i, j] for x in xs[1:])]


def eye(n):
    I = pictures("train").reshape(-1, 3, 64, 64, 3); V = np.array(pictures("practice")[:, :NV:5]).reshape(-1, 3, 64, 64, 3); p, pv = P.flatten(0, 1), PV[:, ::5].flatten(0, 1)
    w = World().to(dev); pre = Forecast(0).to(dev); ps, o, sch = adam([*w.eye.parameters(), *pre.parameters()], 1e-3, n); none = lambda k: torch.zeros(k, 0, device=dev)
    for it in range(1, n + 1):
        i = np.random.randint(len(I), size=B); z = w.eye(vary(torch.from_numpy(I[i]).to(dev).flatten(0, 1), 3)).view(B, 3, -1); a, b = pre(z[:, 0], p[i], none(B))
        miss = F.mse_loss(a, z[:, 1]) + F.mse_loss(b, z[:, 2]); spread = sigreg(z.flatten(0, 1)); step(miss + .05 * spread, ps, o, sch)
        if it % 500 == 0:
            w.eval(); pre.eval()
            def missed(J, q):
                with torch.no_grad(): z = torch.cat([w.eye(torch.from_numpy(a).to(dev)) for a in np.array_split(J.reshape(-1, 64, 64, 3), 12)]).view(-1, 3, DZ); a, b = pre(z[:, 0], q, none(len(z))); return F.mse_loss(a, z[:, 1]).item(), F.mse_loss(b, z[:, 2]).item(), z.flatten(0, 1).var(0).mean().item() ** .5
            k = np.arange(0, len(I), 38); log(it, f"evenness {spread.item():.2f} | missed after closing, at the end, spread: training sites %.3f %.3f %.2f, practice sites %.3f %.3f %.2f" % (*missed(I[k], p[k]), *missed(V, pv))); w.train(); pre.train()
            torch.save(w.eye.state_dict(), f"{RUN}/eye_{tag}.pt")


def pixels(n):
    I = pictures("train").reshape(-1, 3, 64, 64, 3); V = np.array(pictures("practice")[:, :NV:5, 0]).reshape(-1, 64, 64, 3); p, y, pv, yv = P.flatten(0, 1), Y.flatten(), PV[:, ::5].flatten(0, 1), YV[:, ::5].flatten()
    e, f, g = Eye().to(dev), Trunk(DZ, 1, 0).to(dev), nn.Linear(DZ, 2).to(dev); ps, o, sch = adam([*e.parameters(), *f.parameters(), *g.parameters()], 1e-3, n); o.param_groups[0]["weight_decay"] = .05; none = lambda k: torch.zeros(k, 0, device=dev); best = Best(f"{RUN}/pixels_{tag}.pt")
    for it in range(1, n + 1):                             # 768 pictures a step, like the world model's eye: 512 before the grab, 256 after it
        i, k = np.random.randint(len(I), size=2 * B), np.random.randint(len(I), size=B); h = np.arange(B) % 2; z = e(vary(torch.cat([grab(I, i, 0), grab(I, k, 1 + h)])))
        loss = bce(f(z[:2 * B], p[i], none(2 * B))[:, 0], y[i]) + .5 * bce(g(z[2 * B:])[np.arange(B), h], y[k]); step(loss, ps, o, sch)
        if it % 250 == 0:
            e.eval(); f.eval(); odds = lambda J, q: torch.cat([f(e(torch.from_numpy(a).to(dev)), b, none(len(b)))[:, 0] for a, b in zip(np.array_split(J, 8), q.tensor_split(8))]).sigmoid()
            with torch.no_grad(): v = ((odds(V, pv) - yv) ** 2).mean().item()
            best(v, it, lambda: dict(eye=e.state_dict(), f=f.state_dict()))
            if it % 500 == 0:
                j = np.arange(0, len(I), 38)
                with torch.no_grad(): t = ((odds(I[j, 0], p[j]) - y[j]) ** 2).mean().item()
                log(it, f"Brier on training pictures {t:.4f}, on practice sites {v:.4f} (best {best.v:.4f} at {best.at})")
            e.train(); f.train()


def memory(n):
    Z, ZV = T(codes_of("train", "wm")), T(codes_of("practice", "wm")[:, :NV]); w = World().to(dev); ps, o, sch = adam([*w.read.parameters(), *w.f.parameters()], 6e-4, n); best = Best(f"{RUN}/memory_{tag}.pt")
    def missed(z, p, k):
        with torch.no_grad(): a, b, _ = forecast(w, z, p, remember(len(z), k)); return F.mse_loss(a, z[:, K:, 1]).item(), F.mse_loss(b, z[:, K:, 2]).item()
    for it in range(1, n + 1):
        z, p = shuffled(Z, P); a, b, _ = forecast(w, z, p, remember(W)); step(F.mse_loss(a, z[:, K:, 1]) + F.mse_loss(b, z[:, K:, 2]), ps, o, sch)
        if it % 200 == 0:
            r = [missed(ZV, PV, k) for k in (0, 50, 200)]; best(sum(r[1]) + sum(r[2]), it, lambda: dict(read=w.read.state_dict(), f=w.f.state_dict()))
            if it % 1000 == 0: tr = missed(Z[0, ::8], P[::8], 50); log(it, "practice sites, missed after closing / at the end with 0, 50, 200 past attempts:", *("%.3f/%.3f" % x for x in r), "| training sites with 50: %.3f/%.3f" % tr, f"| best at {best.at}")


def direct(n, src):
    Z, ZV = T(codes_of("train", src)), T(codes_of("practice", src)[:, :NV]); ST = Z.shape[1]; lab = int(os.environ.get("LAB", ST)); name = f"{src}_{tag}" + (f"_L{lab}" if lab < ST else ""); q = np.sort(np.random.default_rng(5 + seed).permutation(ST)[:lab]); w = load_world() if src == "wmf" else None
    m, s = Z[..., 0, :].mean((0, 1, 2)), Z[..., 0, :].std((0, 1, 2)) + 1e-3; am, sd = (Z[..., 1:, :].mean((0, 1, 2)).flatten(), Z[..., 1:, :].std((0, 1, 2)).flatten() + 1e-3) if w else (None, None); Z, y, p = Z[:, q], Y[q], P[q]; layers = int(os.environ.get("LAYERS", 3))
    d = Direct(Z.shape[-1], src != "hand", 2 * DZ if w else 0, layers).to(dev); ps, o, sch = adam(d.parameters(), 5e-4, n); best = Best(f"{RUN}/direct_{name}.pt")
    for g in o.param_groups: g["weight_decay"] = .03
    def ask(z, p, y, keep):
        more = None
        if w:
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=torch.is_grad_enabled()): a, b, _ = forecast(w, z, p, keep); more = (torch.cat([a, b], -1) - am) / sd
        zn = (z - m) / s; return d(zn[:, K:, 0], p[:, K:], zn[:, :K], p[:, :K], y[:, :K], keep, more)
    for it in range(1, n + 1):
        zb, pb, yb = shuffled(Z, p, y); step(bce(ask(zb, pb, yb, remember(W)), yb[:, K:]), ps, o, sch)
        if it % 200 == 0:
            d.eval()
            with torch.no_grad(): r = [((ask(ZV, PV, YV, remember(len(ZV), k)).sigmoid() - YV[:, K:]) ** 2).mean().item() for k in (0, 50, 200)]
            d.train(); best(r[1] + r[2], it, lambda: dict(d=d.state_dict(), m=m, s=s, am=am, sd=sd, layers=layers))
            if it % 1000 == 0: log(name, it, "practice sites, Brier with 0, 50, 200 past attempts:", *("%.4f" % x for x in r), f"| best sum {best.v:.4f} at {best.at}")


def head(n):
    Z, ZV = T(codes_of("train", "wm")), T(codes_of("practice", "wm")[:, :NV]); w = load_world()
    def feats(z, p, keep):
        with torch.no_grad(): a, b, c = forecast(w, z, p, keep); x = torch.cat([a, b, p[:, K:]], -1); return dict(ahead=x, all=torch.cat([x, z[:, K:, 0], c[:, None].expand(-1, x.shape[1], -1)], -1))
    H = {k: reader(d).to(dev) for k, d in READERS.items()}; O = {k: adam(h.parameters(), 1e-3, n) for k, h in H.items()}; best = {k: Best(f"{RUN}/head_{k}_{tag}.pt") for k in H}
    for _, o, _ in O.values(): o.param_groups[0]["weight_decay"] = .03
    for it in range(1, n + 1):
        z, p, y = shuffled(Z, P, Y); x = feats(z, p, remember(W))
        for k, h in H.items(): step(bce(h(x[k])[..., 0], y[:, K:]), *O[k])
        if it % 200 == 0:
            xs = [feats(ZV, PV, remember(len(ZV), k)) for k in (0, 50, 200)]
            for k, h in H.items():
                h.eval()
                with torch.no_grad(): r = [((h(x[k])[..., 0].sigmoid() - YV[:, K:]) ** 2).mean().item() for x in xs]
                h.train(); best[k](r[1] + r[2], it, h.state_dict)
                if it % 1000 == 0: log(k, it, "practice sites, Brier with 0, 50, 200 past attempts:", *("%.4f" % v for v in r), f"| best sum {best[k].v:.4f} at {best[k].at}")


def codes(src):
    name, q = src.split("_"); s = torch.load(f"{RUN}/{dict(z='eye', x='pixels')[name]}_{tag}.pt", map_location=dev); e = Eye().to(dev).eval(); e.load_state_dict(s.get("eye", s)); views = VIEWS if q == "train" else 1; o = []
    with torch.no_grad():
        for v in range(views):                             # version 0 is the real picture; the others change a whole site at once, as if it were another site
            o.append(np.stack([torch.cat([e(b) for b in (lambda x: vary(x, len(x)) if v else x)(torch.from_numpy(np.array(site).reshape(-1, 64, 64, 3)).to(dev)).split(600)]).view(-1, 3, DZ).cpu().numpy() for site in pictures(q)]))
    np.save(f"{RUN}/{name}_{q}_{tag}.npy", np.stack(o) if q == "train" else o[0]); log(src, "saved")


if __name__ == "__main__":
    stage, seed = sys.argv[1], int(sys.argv[2]); src = sys.argv[3] if len(sys.argv) > 3 else ""; tag = f"s{seed}"; t0 = time.time(); log = lambda *a: print(f"[{stage} {tag}] {time.time() - t0:5.0f}s", *a, flush=True)
    r = 1000 * seed + 10 * ["eye", "memory", "pixels", "direct", "head", "codes"].index(stage) + (SOURCES.index(src) if src in SOURCES else 0); torch.manual_seed(r); np.random.seed(r)
    if stage == "codes": codes(src); sys.exit()
    D, V = np.load(f"{RUN}/train.npz"), np.load(f"{RUN}/practice.npz"); NV = int(V["NA"]); P, Y, PV, YV = plan_in(T(D["plan"])), T(D["fail"]), plan_in(T(V["plan"][:, :NV])), T(V["fail"]); n = int(os.environ.get("STEPS", STEPS[stage]))
    dict(eye=eye, pixels=pixels, memory=memory, head=head).get(stage, lambda n: direct(n, src))(n)
