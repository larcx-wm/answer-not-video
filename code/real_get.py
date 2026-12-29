"""Fetches one outside camera view per RoboArena attempt, keeps 16 small frames and throws the video away. Stops at 4.8 GB.
Needs the file list and the session notes from the dataset page (tree.json, metas.json); nothing personal from the notes is kept."""
import json, re, os, sys, io, time, threading, urllib.request, urllib.parse, urllib.error, numpy as np, yaml, av
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
SRC, OUT = sys.argv[1], os.path.join(os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")), "real"); os.makedirs(f"{OUT}/frames", exist_ok=True); B = "https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026/resolve/main/"; AT = [0, 5, 10, 20, 30, 50, 80, 110, 140, 170, 200, 240, 280, 320, 360, 10 ** 9]
SITES = dict(frodobots="frodo", berkeley="berk|bekel|ucb|bair", austin="austin|ut ", montreal="montr|udem|mila", yonsei="yonsei", upenn="penn", stanford="stanf", nvidia="nvidia", washington="wash|uw"); MAIN = "pi0_droid paligemma_fast_droid paligemma_fast_specialist_droid paligemma_vq_droid paligemma_diffusion_droid pi0_fast_droid paligemma_binning_droid pi05_droid".split()
site = lambda s: next((k for k, p in SITES.items() if re.search(p, str(s).lower())), "other")
size = {t["path"]: t["size"] for t in json.load(open(f"{SRC}/tree.json")) if t["type"] == "file"}; by = {}
for p in size: by.setdefault(tuple(p.split("/")[1:3]), []).append(p) if p.count("/") == 3 else None
rows = []
for k, y in json.load(open(f"{SRC}/metas.json")).items():
    y = yaml.safe_load(y); s = site(y.get("evaluation_location"))
    for ab, p in (y.get("policies") or {}).items():
        f = [q for q in by.get((k, f"{ab}_{p['policy_name']}"), []) if q.endswith("_video_right.mp4") or q.endswith("_video_left.mp4")]
        if s != "other" and p["policy_name"] in MAIN and f: f.sort(key=lambda q: "_right" not in q); rows.append(dict(session=k, site=s, slot=ab, policy=p["policy_name"], ok=int(p["binary_success"]), partial=p.get("partial_success"), steps=p.get("duration"), text=y.get("language_instruction"), when=str(y.get("session_creation_timestamp"))[:10], file=f[0], bytes=size[f[0]]))
fr = sorted({r["session"] for r in rows if r["site"] == "frodobots"}); keep = set(np.random.default_rng(0).choice(fr, min(len(fr), 560), replace=False)); rows = [r for r in rows if r["site"] != "frodobots" or r["session"] in keep]
np.random.default_rng(1).shuffle(rows); total = 0; cut = []
for r in rows:
    if total + r["bytes"] < 4.8e9: total += r["bytes"]; cut.append(r)
rows = sorted(cut, key=lambda r: r["file"]); json.dump(rows, open(f"{OUT}/rows.json", "w")); print(len(rows), "attempts", total / 1e9, "GB", flush=True)
gate = threading.Lock(); nxt = [0.0]; fail = []; done = [0]; os.makedirs(f"{OUT}/frames", exist_ok=True)
def get(i):
    out = f"{OUT}/frames/{i}.npz"
    if os.path.exists(out): return
    for tries in range(8):
        with gate: w = max(0, nxt[0] - time.time()); nxt[0] = max(nxt[0], time.time()) + .30
        time.sleep(w)
        try: b = urllib.request.urlopen(urllib.request.Request(B + urllib.parse.quote(rows[i]["file"]), headers={"User-Agent": "python-urllib"}), timeout=60).read(); break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                with gate: nxt[0] = max(nxt[0], time.time() + float(e.headers.get("Retry-After") or 60))
            else: time.sleep(5)
        except Exception: time.sleep(5)
    else: fail.append(i); return
    fs = []; want = set(AT); last = None
    with av.open(io.BytesIO(b)) as c:
        c.streams.video[0].thread_type = "NONE"
        for n, f in enumerate(c.decode(video=0)):
            last = f
            if n in want: fs.append((n, f.to_image().resize((224, 126), Image.BILINEAR)))
    fs = [x for x in fs][:15]; fs.append((n, last.to_image().resize((224, 126), Image.BILINEAR))); j = []
    for _, im in fs: q = io.BytesIO(); im.save(q, "JPEG", quality=92); j.append(np.frombuffer(q.getvalue(), np.uint8))
    np.savez(out + ".tmp.npz", at=[x for x, _ in fs], n=n + 1, len=[len(x) for x in j], jpg=np.concatenate(j)); os.replace(out + ".tmp.npz", out); done[0] += 1
    if done[0] % 500 == 0: print(done[0], "done", len(fail), "failed", flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(get, range(len(rows))))
print("finished", done[0], "failed", fail[:20], len(fail))
