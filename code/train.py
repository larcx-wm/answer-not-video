"""train.py <eye|memory|pixels|direct> <seed> [sites]     sites = how many other sites' recordings are used (default all 320)
eye     world model without memory, from pictures and plans only. Saves the codes of every picture.
memory  the reader and the forecast with memory, on the fixed codes. No labels.
pixels  the direct rival's own eye: picture before + plan -> failed or not, trained on the other sites' labels.
direct  the direct rival with memory, on its own eye's codes (own), on the world model's codes (wm) and on the engineer's exact measurements (hand).
head    turns the world model's forecast into odds with the other sites' labels. The world model stays fixed."""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
from nets import *
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); dev = device(); E = lambda k, d: type(d)(os.environ.get(k, d))
if __name__ == "__main__":
    stage, seed = sys.argv[1], int(sys.argv[2]); S = int(sys.argv[3]) if len(sys.argv) > 3 else 320; tag = f"s{seed}_{S}"; t0 = time.time(); log = lambda *a: print(f"[{stage} {tag}] {time.time()-t0:5.0f}s", *a, flush=True)
    torch.manual_seed(1000 * seed + S + dict(eye=1, memory=2, pixels=3, direct=4, head=5)[stage]); D = np.load(f"{RUN}/train.npz"); VS = np.load(f"{RUN}/practice.npz"); NV = int(VS["NA"]); pick = np.random.default_rng(77 + seed).permutation(320)[:S]; pick.sort()
    T = lambda a, ty=torch.float32: torch.tensor(np.asarray(a), dtype=ty, device=dev); P = plan_in(T(D["plan"][pick])); Y = T(D["fail"][pick]); PV = plan_in(T(VS["plan"][:, :NV])); YV = T(VS["fail"]); N = P.shape[1]
    if stage in ("eye", "pixels"):
        I = torch.from_numpy(np.load(f"{RUN}/train_img.npy", mmap_mode="r")[pick]).to(dev).flatten(0, 1); p, y = P.flatten(0, 1), Y.flatten(); IV = torch.from_numpy(np.load(f"{RUN}/practice_img.npy", mmap_mode="r")[:, :NV:5].copy()).to(dev).flatten(0, 1); pv, yv = PV[:, ::5].flatten(0, 1), YV[:, ::5].flatten(); B = 256; log("pictures ready", len(I))
        def codes(eye, which, k):
            a = np.load(f"{RUN}/{which}_img.npy", mmap_mode="r"); o = np.empty((a.shape[0], a.shape[1], k, DZ), np.float32)
            with torch.no_grad():
                for s in range(a.shape[0]): o[s] = torch.cat([eye(q) for q in torch.from_numpy(a[s, :, :k].reshape(-1, 64, 64, 3).copy()).to(dev).split(600)]).view(-1, k, DZ).cpu().numpy()
            return o
    if stage == "eye":
        w = World().to(dev); pre = Forecast(0).to(dev); n = E("S1", 6000); ps, o, sch = adam([*w.eye.parameters(), *pre.parameters()], 1e-3, n); c0 = torch.zeros(B, 0, device=dev)
        for it in range(n):
            i = torch.randint(len(I), (B,), device=dev); z = w.eye(I[i].flatten(0, 1)).view(B, 3, -1); a, b = pre(z[:, 0], p[i], c0); lp = F.mse_loss(a, z[:, 1]) + F.mse_loss(b, z[:, 2]); lr = sigreg(z.flatten(0, 1)); step(lp + E("LAM", .05) * lr, ps, o, sch)
            if it % 1000 == 0 or it == n - 1:
                w.eval(); pre.eval()
                with torch.no_grad(): zv = torch.cat([w.eye(q) for q in IV.flatten(0, 1).split(1500)]).view(-1, 3, DZ); a, b = pre(zv[:, 0], pv, torch.zeros(len(zv), 0, device=dev)); v = zv.flatten(0, 1).var(0).mean().item(); log(it, "train %.3f sigreg %.2f | practice sites: share missed after closing %.3f, at the end %.3f, spread %.2f" % (lp.item(), lr.item(), F.mse_loss(a, zv[:, 1]).item() / v, F.mse_loss(b, zv[:, 2]).item() / v, v ** .5))
                w.train(); pre.train()
        w.eval(); torch.save(w.eye.state_dict(), f"{RUN}/eye_{tag}.pt")
        for q, k in (("train", 3), ("practice", 3), ("test", 3)):
            if os.path.exists(f"{RUN}/{q}.npz"): np.save(f"{RUN}/z_{q}_{tag}.npy", codes(w.eye, q, k)); log("codes", q)
    if stage == "pixels":
        eye = Eye().to(dev); f = Trunk(DZ, 1, 0).to(dev); n = E("S3", 4000); ps, o, sch = adam([*eye.parameters(), *f.parameters()], 1e-3, n); c0 = torch.zeros(B * 3, 0, device=dev); best = 9; I = I[:, 0].clone(); IV = IV[:, 0].clone()
        for it in range(n):
            i = torch.randint(len(I), (B * 3,), device=dev); l = F.binary_cross_entropy_with_logits(f(eye(I[i]), p[i], c0)[:, 0], y[i]); step(l, ps, o, sch)
            if (it + 1) % 250 == 0:                                                       # keep the version that does best on practice sites
                eye.eval(); f.eval()
                with torch.no_grad(): lv = torch.cat([f(eye(a), b, a.new_zeros((len(a), 0), dtype=torch.float32))[:, 0] for a, b in zip(IV.split(1000), pv.split(1000))]); vb = ((lv.sigmoid() - yv) ** 2).mean().item()
                if vb < best: best = vb; torch.save(dict(eye=eye.state_dict(), f=f.state_dict()), f"{RUN}/pixels_{tag}.pt")
                if (it + 1) % 500 == 0: log(it + 1, "train %.3f | practice sites Brier %.4f (best %.4f)" % (l.item(), vb, best))
                eye.train(); f.train()
        eye.load_state_dict(torch.load(f"{RUN}/pixels_{tag}.pt")["eye"]); eye.eval()
        for q in ("train", "practice", "test"):
            if os.path.exists(f"{RUN}/{q}.npz"): np.save(f"{RUN}/x_{q}_{tag}.npy", codes(eye, q, 3)); log("codes", q)
    if stage in ("memory", "direct", "head"):
        W = 48; K = 200; Q = N - K
        def some(n):                                                                       # how many past attempts are remembered: often few, up to 200
            r = torch.rand(n, device=dev); k = torch.where(r < .1, 0 * r, torch.exp(torch.rand(n, device=dev) * np.log(K + 1))); return torch.arange(K, device=dev)[None] < k[:, None]
    if stage == "memory":
        Z = T(np.load(f"{RUN}/z_train_{tag}.npy")[pick]); ZV = T(np.load(f"{RUN}/z_practice_{tag}.npy")[:, :NV]); w = World().to(dev); n = E("S2", 12000); ps, o, sch = adam([*w.read.parameters(), *w.f.parameters()], 6e-4, n); best = 9
        def run(z, pl, keep, q): c = w.read(torch.cat([z[:, :K].flatten(2), pl[:, :K]], -1), keep)[:, None].expand(-1, q, -1); return w.f(z[:, K:K + q, 0], pl[:, K:K + q], c)
        for it in range(n):
            i = torch.randint(len(Z), (W,), device=dev)[:, None]; j = torch.rand(W, N, device=dev).argsort(1); z, pl = Z[i, j], P[i, j]; a, b = run(z, pl, some(W), Q); step(F.mse_loss(a, z[:, K:, 1]) + F.mse_loss(b, z[:, K:, 2]), ps, o, sch)
            if (it + 1) % 1000 == 0:
                with torch.no_grad(): r = [[F.mse_loss(u, ZV[:, K:, h + 1]).item() for h, u in enumerate(run(ZV, PV, torch.arange(K, device=dev)[None].expand(len(ZV), -1) < k, NV - K))] for k in (0, 50, 200)]
                if sum(r[1]) + sum(r[2]) < best: best = sum(r[1]) + sum(r[2]); torch.save(dict(read=w.read.state_dict(), f=w.f.state_dict()), f"{RUN}/memory_{tag}.pt")
                if (it + 1) % 2000 == 0: log(it + 1, "practice sites, error after closing / at the end with 0, 50, 200 past attempts:", " ".join("%.3f/%.3f" % tuple(x) for x in r))
    if stage == "direct":
        for src in ("own", "wm", "hand"):
            pre = dict(own="x", wm="z", hand="")[src]; Z = T(np.load(f"{RUN}/{pre}_train_{tag}.npy")[pick]) if pre else T(D["hand"][pick])[:, :, None]; ZV = T(np.load(f"{RUN}/{pre}_practice_{tag}.npy")[:, :NV]) if pre else T(VS["hand"][:, :NV])[:, :, None]; m, s = Z[:, :, 0].mean((0, 1)), Z[:, :, 0].std((0, 1)) + 1e-3; Z, ZV = (Z - m) / s, (ZV - m) / s; d = Direct(Z.shape[-1], bool(pre)).to(dev); n = E("S4", 5000); ps, o, sch = adam(d.parameters(), 5e-4, n); best = 9
            for g in o.param_groups: g["weight_decay"] = .03
            for it in range(n):
                i = torch.randint(len(Z), (W,), device=dev)[:, None]; j = torch.rand(W, N, device=dev).argsort(1); z, pl, y = Z[i, j], P[i, j], Y[i, j]; step(F.binary_cross_entropy_with_logits(d(z[:, K:, 0], pl[:, K:], z[:, :K], pl[:, :K], y[:, :K], some(W)), y[:, K:]), ps, o, sch)
                if (it + 1) % 250 == 0:
                    with torch.no_grad(): r = [((d(ZV[:, K:, 0], PV[:, K:], ZV[:, :K], PV[:, :K], YV[:, :K], torch.arange(K, device=dev)[None].expand(len(ZV), -1) < k).sigmoid() - YV[:, K:]) ** 2).mean().item() for k in (0, 50, 200)]
                    if r[1] + r[2] < best: best = r[1] + r[2]; torch.save(dict(d=d.state_dict(), m=m, s=s), f"{RUN}/direct_{src}_{tag}.pt")
                    if (it + 1) % 1000 == 0: log(src, it + 1, "practice sites Brier with 0, 50, 200 past attempts:", " ".join("%.4f" % x for x in r), "best sum %.4f" % best)
    if stage == "head":
        Z = T(np.load(f"{RUN}/z_train_{tag}.npy")[pick]); ZV = T(np.load(f"{RUN}/z_practice_{tag}.npy")[:, :NV]); w = World().to(dev); q = torch.load(f"{RUN}/memory_{tag}.pt"); w.read.load_state_dict(q["read"]); w.f.load_state_dict(q["f"]); w.requires_grad_(False)
        def feats(z, pl, keep): c = w.read(torch.cat([z[:, :K].flatten(2), pl[:, :K]], -1), keep)[:, None].expand(-1, z.shape[1] - K, -1); a, b = w.f(z[:, K:, 0], pl[:, K:], c); return dict(ahead=torch.cat([a, b, pl[:, K:]], -1), all=torch.cat([a, b, pl[:, K:], z[:, K:, 0], c], -1))
        for src, di in (("ahead", 2 * DZ + DP), ("all", 3 * DZ + DP + DC)):
            h = nn.Sequential(nn.Linear(di, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 1)).to(dev); n = E("S5", 4000); ps, o, sch = adam(h.parameters(), 1e-3, n); best = 9
            for g in o.param_groups: g["weight_decay"] = .03
            for it in range(n):
                i = torch.randint(len(Z), (W,), device=dev)[:, None]; j = torch.rand(W, N, device=dev).argsort(1); step(F.binary_cross_entropy_with_logits(h(feats(Z[i, j], P[i, j], some(W))[src])[..., 0], Y[i, j][:, K:]), ps, o, sch)
                if (it + 1) % 250 == 0:
                    h.eval()
                    with torch.no_grad(): r = [((h(feats(ZV, PV, torch.arange(K, device=dev)[None].expand(len(ZV), -1) < k)[src])[..., 0].sigmoid() - YV[:, K:]) ** 2).mean().item() for k in (0, 50, 200)]
                    h.train()
                    if r[1] + r[2] < best: best = r[1] + r[2]; torch.save(h.state_dict(), f"{RUN}/head_{src}_{tag}.pt")
                    if (it + 1) % 1000 == 0: log(src, it + 1, "practice sites Brier with 0, 50, 200 past attempts:", " ".join("%.4f" % x for x in r), "best sum %.4f" % best)
