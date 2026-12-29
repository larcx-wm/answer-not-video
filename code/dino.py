"""Frozen features from a large pretrained picture model (DINOv2 small). No labels of this project are used.
dino.py <split>                    the picture before the grab: whole, and a close-up turned to the planned grab. For the small classifiers.
                                   The close-up uses the camera position the robot believes in, not the site's true one, as a real robot would.
dino.py <split> all [part parts]   all three pictures of every attempt (first token and average of the picture tokens), saved as dino_all_<split>.npy.
                                   Half of the world model's code, and what "label the logs yourself" may read endings from. The training sites get DV versions
                                   (other colours, brightness and shift for a whole site, like the codes of the other eyes)."""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel
from nets import device
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); dev = device()
pos, look = np.array([0, -.36, .30]), np.array([.012, 0, .062]); f = look - pos; f /= np.linalg.norm(f); rt = np.cross(f, [0, 0, 1]); rt /= np.linalg.norm(rt); up = np.cross(rt, f); foc = 1 / np.tan(np.radians(23))
def pix(p): d = p - pos; w = d @ f; return np.stack([foc * (d @ rt) / w, -foc * (d @ up) / w], -1)                                 # picture coordinates from -1 to 1
def closeup(plan):
    c = np.stack([plan[:, 0], plan[:, 1], np.full(len(plan), .02)], 1); u = np.stack([np.cos(plan[:, 2]), np.sin(plan[:, 2]), np.zeros(len(plan))], 1) * .05; v = np.stack([-u[:, 1], u[:, 0], u[:, 2]], 1); o, a, b = pix(c), pix(c + u), pix(c + v); return np.stack([np.stack([a[:, 0] - o[:, 0], b[:, 0] - o[:, 0], o[:, 0]], 1), np.stack([a[:, 1] - o[:, 1], b[:, 1] - o[:, 1], o[:, 1]], 1)], 1)
DV = 2


def all_pictures(q, part=0, parts=1):
    """Sites x attempts x 3 pictures x 768 numbers, with a first axis of DV versions for the training sites. Several parts can fill the same file."""
    from train import coloured, shifted
    I = np.load(f"{RUN}/{q}_img.npy", mmap_mode="r"); S, N = I.shape[:2]; V = DV if q == "train" else 1; path, shape = f"{RUN}/dino_all_{q}.npy", (*((V,) if q == "train" else ()), S, N, 3, 768); m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); torch.manual_seed(900 + part)
    if part == 0: np.lib.format.open_memmap(path + ".tmp.npy", "w+", np.float16, shape).flush()
    while not os.path.exists(path + ".tmp.npy") or os.path.getsize(path + ".tmp.npy") < np.prod(shape) * 2: time.sleep(1)
    O = np.lib.format.open_memmap(path + ".tmp.npy", "r+"); mu, sd = (torch.tensor(v).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225))); t0 = time.time()
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16):
        for i in range(part, S, parts):
            for v in range(V):
                x = torch.from_numpy(np.array(I[i]).reshape(-1, 64, 64, 3)); x = (coloured(shifted(x, len(x)), len(x)) if v else x.float()).permute(0, 3, 1, 2) / 255
                h = torch.cat([(lambda t: torch.cat([t[:, 0], t[:, 1:].mean(1)], -1))(m(pixel_values=(F.interpolate(b, (126, 126), mode="bilinear") - mu) / sd).last_hidden_state.float()) for b in x.split(180)]).view(N, 3, 768).numpy()
                if V > 1: O[v, i] = h
                else: O[i] = h
            print(f"{time.time() - t0:.0f}s site {i} of {S}", flush=True)
    O.flush(); open(f"{path}.{part}of{parts}", "w").close()
    if all(os.path.exists(f"{path}.{k}of{parts}") for k in range(parts)): os.replace(path + ".tmp.npy", path); [os.remove(f"{path}.{k}of{parts}") for k in range(parts)]


if __name__ == "__main__":
    if sys.argv[2:3] == ["all"]: torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); all_pictures(sys.argv[1], *map(int, sys.argv[3:5])); sys.exit()
    q = sys.argv[1]; m = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval(); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); D = np.load(f"{RUN}/{q}.npz"); I = np.load(f"{RUN}/{q}_img.npy", mmap_mode="r"); S, N = I.shape[:2]; P = D["plan"].reshape(-1, 6); idx = np.random.default_rng(0).permutation(S * N)[:8000] if q == "train" else np.arange(S * N); mu, sd = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225))); out = dict(crop=[], full=[])
    with torch.no_grad():
        for b in np.array_split(idx, max(1, len(idx) // 256)):
            x = torch.from_numpy(np.stack([I[k // N, k % N, 0] for k in b])).to(dev).permute(0, 3, 1, 2).float() / 255; g = F.affine_grid(torch.tensor(closeup(P[b]), dtype=torch.float32, device=dev), (len(b), 3, 126, 126), align_corners=False).clamp(-.98, .98)
            for k, y in (("crop", F.grid_sample(x, g, align_corners=False)), ("full", F.interpolate(x, (126, 126), mode="bilinear"))): h = m(pixel_values=(y - mu) / sd).last_hidden_state; t = h[:, 1:].view(len(b), 9, 9, -1); out[k].append(torch.cat([h[:, 0], t[:, 3:6, 3:6].mean((1, 2))], -1).cpu().numpy())
            if len(out["crop"]) == 1 and q == "practice":
                import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; fig, ax = plt.subplots(2, 10, figsize=(15, 3.2)); y = F.grid_sample(x, g, align_corners=False)
                for i in range(10): ax[0, i].imshow(x[i * 9].permute(1, 2, 0).cpu()); ax[1, i].imshow(y[i * 9].permute(1, 2, 0).cpu()); ax[0, i].axis("off"); ax[1, i].axis("off")
                plt.savefig(f"{RUN}/crops.png", dpi=60)
    for k, v in out.items(): v = np.concatenate(v).astype(np.float32); np.save(f"{RUN}/dino_{k}_{q}.npy", v if q == "train" else v.reshape(S, N, -1)); print(q, k, v.shape)
