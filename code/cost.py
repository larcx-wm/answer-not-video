"""cost.py      mark 7, reported only: how long the frozen winners need at one new site before they can answer, on one processor thread.
One practice site, one question, 50 local attempts, nothing shared with other sites. Everything trained on the other sites is taken as given: the networks, and the codes of their recordings.
Both start with the codes of the local pictures. Then
world model      the world model's memory reads the attempts, forecasts the grab, and a small classifier is fitted to the attempts
rival 3          a small classifier learns what failing looks like, labels the 76,800 recordings, and three networks with one output are trained on them for as many steps as were chosen on the practice sites
Writes results/cost.json."""
import os, sys, json, time, numpy as np, torch
torch.set_num_threads(1)
from transformers import AutoModel
from local import gpc, squash
torch.set_default_dtype(torch.float32)
from nets import *; from look import pick, NA; from train import load_world, RUN, K, W
HERE = os.path.dirname(os.path.abspath(__file__)); ch = json.load(open(f"{HERE}/choices.json")); C = json.load(open(f"{HERE}/choices_auto_s0.json")); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
D, TR, I = np.load(f"{RUN}/practice.npz"), np.load(f"{RUN}/train.npz"), np.load(f"{RUN}/practice_img.npy", mmap_mode="r"); j = pick(40, 50, 0)[0]; y = D["fail"][0, j].astype(float); base = float(TR["fail"].mean()); ZT = np.load(f"{RUN}/z_train_s0.npy", mmap_mode="r"); Z = np.load(f"{RUN}/z_practice_s0.npy")[0]; P, PT = plan_in(T(D["plan"][0])), plan_in(T(TR["plan"])); ask = NA
clock = {}; t = time.time()
def lap(k): global t; clock[k] = round(time.time() - t, 2); t = time.time()


with torch.no_grad():                                                                       # the codes of 50 x 3 pictures and of the picture before the new grab
    x = torch.from_numpy(np.concatenate([np.array(I[0][np.sort(j)]).reshape(-1, 64, 64, 3), np.array(I[0, ask, :1])])); e = Eye().eval(); s = torch.load(f"{RUN}/eye_s0.pt", map_location="cpu"); e.load_state_dict(s.get("eye", s)); m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); w = [load_world(f"s0{h}") for h in ("", "a", "b")]; t = time.time()
    e(x); m(pixel_values=F.interpolate(x.permute(0, 3, 1, 2).float() / 255, (126, 126), mode="bilinear")); lap("codes of the local pictures, both methods")
    keep = torch.ones(1, 50, dtype=torch.bool); mem = torch.cat([T(Z[j]).flatten(1), P[j]], -1)[None]; f = 0
    for a in w: c = a.read(mem, keep); f = f + torch.cat(a.f(T(Z[None, [ask], 0]), P[None, [ask]], c[:, None]), -1) / 3
    miss = 0
    for h in range(5):
        i, o = np.arange(50) % 5 != h, np.arange(50) % 5 == h; g = 0
        for a in w: g = g + torch.cat(a.f(T(Z[None, j[o], 0]), P[None, j[o]], a.read(mem[:, i], keep[:, i])[:, None].expand(-1, 10, -1)), -1) / 3
        miss = miss + (T(Z[j[o], 1:]).flatten(1) - g[0]).sum(0) / 60
    after = np.array(ZT[0].reshape(-1, 3, DW)[:8000, 1:], float).reshape(-1, 2 * DW); a, b = squash(after, Z[j, 1:].reshape(1, 50, -1).astype(float), (f + miss).numpy()[0][None].astype(float), k=24); gpc(a, y[None], b, base, 4, 3); lap("world model: forecast and small classifier")
both, k, amp, ls = C["labelA|50"]; assert both in (0, 3); c = slice(DW - 64 if both else 0, None); et = np.array(ZT[0][:, :, 2, c], float).reshape(-1, DW - (c.start or 0)); a, b = squash(et[:8000], Z[j, 2][None][..., c].astype(float), et[None], k=k); G = T(np.concatenate([gpc(a, y[None], q, base, amp, ls)[0] for q in np.array_split(b, 8, 1)])).view(len(PT), -1); lap("rival 3: label the recordings")
name = ch["pick|A|rival|50"]; name = name if name in ("auto", "auto_plan", "auto_mem") else "auto_mem"; n, until = C[f"stop|{name}"]; z = T(np.array(ZT)); nets = [Trunk(DW, 1, DC if name == "auto_mem" else 0) for _ in range(3)]; O = [adam(f.parameters(), 1e-3, n) for f in nets]; t = time.time(); N = min(until, 60)
for it in range(N):
    v = torch.randint(len(z), (W,))[:, None]; i = torch.randint(len(PT), (W,))[:, None]; q = torch.rand(W, PT.shape[1]).argsort(1); a, p, g = z[v, i, q], PT[i, q], G[i, q[:, K:]]; site = a[:, K:, 0, :0]
    if name == "auto_mem":
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): site = w[0].read(torch.cat([a[:, :K].flatten(2), p[:, :K]], -1), torch.arange(K)[None] < torch.exp(torch.rand(W, 1) * np.log(K + 1)))[:, None].expand(-1, a.shape[1] - K, -1)
    for f, o in zip(nets, O): step(F.binary_cross_entropy_with_logits(f(a[:, K:, 0], p[:, K:], site)[..., 0], g), *o)
clock[f"rival 3: train three networks ({name}, {until} steps, timed on {N})"] = round((time.time() - t) * until / N, 1)
print(json.dumps(clock, indent=1)); os.makedirs(f"{HERE}/../results", exist_ok=True); json.dump(clock, open(f"{HERE}/../results/cost.json", "w"), indent=1)
