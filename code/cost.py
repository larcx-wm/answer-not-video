"""cost.py      mark 7, reported only: how long the frozen winners need at one new site before they can answer, on one processor thread.
One practice site, one question, 50 local attempts, nothing shared with other sites. Everything trained on the other sites is taken as given: the networks, and the codes of their recordings.
All start with the codes of the local pictures. Then
rival 3                                  a small classifier learns what failing looks like, labels the 76,800 recordings, and three networks with one output are trained on them for as many steps as were chosen on the practice sites
the world model on top of rival 3        the same, and every training attempt is forecast too
the world model, small classifier        its memory reads the attempts, it forecasts the grab, and a small classifier is fitted to the attempts
Writes results/cost.json. "cost.py more" (added after everything was scored) times the rival without any part of the world model, and the world model's version without the forecast. Writes results/cost_more.json."""
import os, sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from transformers import AutoModel
from local import gpc, squash
torch.set_default_dtype(torch.float32)
from nets import *; from look import pick, NA; from train import load_world, Forecaster, RUN, K, W, B, pictures, grab, shifted, coloured
HERE = os.path.dirname(os.path.abspath(__file__)); ch = json.load(open(f"{HERE}/choices.json")); C = json.load(open(f"{HERE}/choices_auto_s0.json")); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
D, TR, I = np.load(f"{RUN}/practice.npz"), np.load(f"{RUN}/train.npz"), np.load(f"{RUN}/practice_img.npy", mmap_mode="r"); j = pick(40, 50, 0)[0]; y = D["fail"][0, j].astype(float); base = float(TR["fail"].mean()); ZT = np.load(f"{RUN}/z_train_s0.npy", mmap_mode="r"); Z = np.load(f"{RUN}/z_practice_s0.npy")[0]; P, PT = plan_in(T(D["plan"][0])), plan_in(T(TR["plan"])); ask = NA
clock = {}; t = time.time()
def lap(k): global t; clock[k] = round(time.time() - t, 2); t = time.time()


with torch.no_grad():                                                                       # the codes of 50 x 3 pictures and of the picture before the new grab
    x = torch.from_numpy(np.concatenate([np.array(I[0][np.sort(j)]).reshape(-1, 64, 64, 3), np.array(I[0, ask, :1])])); e = Eye().eval(); s = torch.load(f"{RUN}/eye_s0.pt", map_location="cpu"); e.load_state_dict(s.get("eye", s)); m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); w = [load_world(f"s0{h}") for h in ("", "a", "b")]; t = time.time()
    e(x); m(pixel_values=F.interpolate(x.permute(0, 3, 1, 2).float() / 255, (126, 126), mode="bilinear")); lap("codes of the local pictures, all methods")
    keep = torch.ones(1, 50, dtype=torch.bool); mem = torch.cat([T(Z[j]).flatten(1), P[j]], -1)[None]; f = 0
    for a in w: c = a.read(mem, keep); f = f + torch.cat(a.f(T(Z[None, [ask], 0]), P[None, [ask]], c[:, None]), -1) / 3
    miss = 0
    for h in range(5):
        i, o = np.arange(50) % 5 != h, np.arange(50) % 5 == h; g = 0
        for a in w: g = g + torch.cat(a.f(T(Z[None, j[o], 0]), P[None, j[o]], a.read(mem[:, i], keep[:, i])[:, None].expand(-1, 10, -1)), -1) / 3
        miss = miss + (T(Z[j[o], 1:]).flatten(1) - g[0]).sum(0) / 60
    after = np.array(ZT[0].reshape(-1, 3, DW)[:8000, 1:], float).reshape(-1, 2 * DW); a, b = squash(after, Z[j, 1:].reshape(1, 50, -1).astype(float), (f + miss).numpy()[0][None].astype(float), k=24); gpc(a, y[None], b, base, 4, 3); lap("world model with a small classifier: forecast and classifier")
both, k, amp, ls = C["labelA|50"]; assert both in (0, 3); c = slice(DW - 64 if both else 0, None); et = np.array(ZT[0][:, :, 2, c], float).reshape(-1, DW - (c.start or 0)); a, b = squash(et[:8000], Z[j, 2][None][..., c].astype(float), et[None], k=k); G = T(np.concatenate([gpc(a, y[None], q, base, amp, ls)[0] for q in np.array_split(b, 8, 1)])).view(len(PT), -1); lap("label the recordings, rival 3 and the world model on top of it")
z, fc = T(np.array(ZT)), Forecaster(0, len(PT)); am, sd = T(ZT[0][..., 1:, :].mean((0, 1))).flatten(), T(ZT[0][..., 1:, :].std((0, 1))).flatten() + 1e-3
def three(who, name, N=60):
    """Three networks of rival 3 with one output, or the same with the forecast on top. Timed on N steps, times the steps chosen on the practice sites (average of the three starts)."""
    stop = np.mean([json.load(open(f"{HERE}/choices_auto_s{k}.json"))[f"stop|{name}"][1] for k in (0, 1, 2)]); ahead, mem = name == "auto_ahead", name in ("auto_mem", "auto_ahead"); nets = [Trunk(3 * DW if ahead else DW, 1, DC if mem else 0) for _ in range(3)]; O = [adam(f.parameters(), 1e-3, 1200) for f in nets]; t = time.time()
    for it in range(N):
        v = torch.randint(len(z), (W,))[:, None]; i = torch.randint(len(PT), (W,))[:, None]; q = torch.rand(W, PT.shape[1]).argsort(1); a, p, g = z[v, i, q], PT[i, q], G[i, q[:, K:]]; keep = torch.arange(K)[None] < torch.exp(torch.rand(W, 1) * np.log(K + 1)); x, site = a[:, K:, 0], a[:, K:, 0, :0]
        if mem:
            with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): site = fc.full.read(torch.cat([a[:, :K].flatten(2), p[:, :K]], -1), keep)[:, None].expand(-1, a.shape[1] - K, -1)
        if ahead: x = torch.cat([x, (fc.unseen(i[:, 0], a, p, keep) - am) / sd], -1)
        for f, o in zip(nets, O): step(F.binary_cross_entropy_with_logits(f(x * 0 if name == "auto_plan" else x, p[:, K:], site)[..., 0], g), *o)
    clock[f"{who}: train three networks ({name}, {stop:.0f} steps, timed on {N})"] = round((time.time() - t) * stop / N, 1)
def own_eye(who, name, N=20):
    """The versions with an eye of their own: three eyes and networks trained on the guessed labels, for the length and the moment chosen on the practice sites. Timed on N steps. What the world model says about the other sites' recordings (table_s0.npy) is taken as given."""
    n, stop = json.load(open(f"{HERE}/choices_auto_own.json"))["stop"] if name == "auto_own" else json.load(open(f"{HERE}/choices_auto_fused.json"))[name]; ahead, more = name == "auto_ownahead", name != "auto_own"; tab = np.load(f"{RUN}/table_s0.npy", mmap_mode="r") if more else None; I = pictures("train").reshape(-1, 3, 64, 64, 3); p, g = PT.flatten(0, 1), G.flatten(); e, f = Eye().train(), Trunk(DZ + 2 * DW * ahead, 1, DC * more); ps, o, sch = adam([*e.parameters(), *f.parameters()], 1e-3, n); none = torch.zeros(2 * B, 0); A = PT.shape[1]; i = np.random.randint(len(I), size=2 * B); grab(I, i, 0); t = time.time()
    for it in range(N):
        i = np.random.randint(len(I), size=2 * B); z = e(coloured(shifted(grab(I, i, 0)))); x = T(tab[it % len(tab)][i // A, i % A]) if more else none
        step(F.binary_cross_entropy_with_logits(f(torch.cat([z, x[:, :2 * DW]], -1) if ahead else z, p[i], x[:, 2 * DW:] if more else none)[..., 0], g[i]), ps, o, sch)
    clock[f"{who}: train three eyes with their networks ({name}, {stop} steps, one timed on {N})"] = round((time.time() - t) * 3 * stop / N, 1)
rival, world = ch["pick|A|rival|50"], ch["pick|A|world|50"]; OWN = ("auto_own", "auto_ownmem", "auto_ownahead"); assert rival in ("auto", "auto_plan", "auto_mem", *OWN[:2]) and (not world.startswith("auto") or world in ("auto_ahead", OWN[2]))
MORE = sys.argv[1:] == ["more"]
for who, name in (("rival without any part of the world model", "auto_own"), ("world model without the forecast", "auto_mem")) if MORE else (("rival 3", rival), ("world model as extra input of rival 3", world)):
    if name.startswith("auto"): (own_eye if name in OWN else three)(who, name)
print(json.dumps(clock, indent=1)); os.makedirs(f"{HERE}/../results", exist_ok=True); json.dump(clock, open(f"{HERE}/../results/cost{'_more' * MORE}.json", "w"), indent=1)
