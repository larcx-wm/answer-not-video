"""Frozen features from a large pretrained picture model (DINOv2 small), of the whole picture and of a close-up turned to the planned grab.   dino.py <split>
The close-up uses the camera position the robot believes in, not the site's true one, as a real robot would."""
import sys, os, numpy as np, torch, torch.nn.functional as F
from transformers import AutoModel
from nets import device
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); dev = device()
pos, look = np.array([0, -.36, .30]), np.array([.012, 0, .062]); f = look - pos; f /= np.linalg.norm(f); rt = np.cross(f, [0, 0, 1]); rt /= np.linalg.norm(rt); up = np.cross(rt, f); foc = 1 / np.tan(np.radians(23))
def pix(p): d = p - pos; w = d @ f; return np.stack([foc * (d @ rt) / w, -foc * (d @ up) / w], -1)                                 # picture coordinates from -1 to 1
def closeup(plan):
    c = np.stack([plan[:, 0], plan[:, 1], np.full(len(plan), .02)], 1); u = np.stack([np.cos(plan[:, 2]), np.sin(plan[:, 2]), np.zeros(len(plan))], 1) * .05; v = np.stack([-u[:, 1], u[:, 0], u[:, 2]], 1); o, a, b = pix(c), pix(c + u), pix(c + v); return np.stack([np.stack([a[:, 0] - o[:, 0], b[:, 0] - o[:, 0], o[:, 0]], 1), np.stack([a[:, 1] - o[:, 1], b[:, 1] - o[:, 1], o[:, 1]], 1)], 1)
if __name__ == "__main__":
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
