"""real_codes.py      describes the kept RoboArena frames with frozen DINOv2 (small): the overall summary plus the average over the picture. Writes $RUN/real/first.npy and later.npy"""
import os, numpy as np, torch
from PIL import Image
from transformers import AutoModel
R = os.path.join(os.environ["RUN"], "real"); N = len(os.listdir(f"{R}/first")); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4))); m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); mu, sd = (torch.tensor(v).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
def codes(x):
    with torch.no_grad(), torch.autocast("cpu", torch.bfloat16): h = m(pixel_values=(torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255 - mu) / sd).last_hidden_state.float()
    return torch.cat([h[:, 0], h[:, 1:].mean(1)], -1).numpy()
first, later = np.empty((N, 768), np.float32), np.empty((N, 3, 768), np.float32)
for a in range(0, N, 32):
    i = range(a, min(a + 32, N)); first[a:a + len(i)] = codes(np.stack([np.asarray(Image.open(f"{R}/first/{k}.png")) for k in i])); later[a:a + len(i)] = codes(np.concatenate([np.load(f"{R}/later/{k}.npz")["x"] for k in i])).reshape(-1, 3, 768)
    if a % 1600 == 0: print(a, flush=True)
np.save(f"{R}/first.npy", first); np.save(f"{R}/later.npy", later); print("done", N)
