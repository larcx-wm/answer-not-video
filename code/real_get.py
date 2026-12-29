"""real_get.py <folder with tree.json and metas.json>      fetches one outside camera view per RoboArena attempt, keeps four small frames and throws the video away

Three things are written to $RUN/real, and they are kept apart on purpose:
inputs.json  what a method may know before an attempt: site, session, time, policy, instruction, camera side
truth.json   how it ended: success, the judge's partial score, length, file size. Opened only by the scorer, and for training on other sites
first/ and later/  the first frame, and the frames at steps 50 and 150 and the last one. Later frames of a scored attempt may not be used.
Nothing about the people who judged the attempts is kept. The left camera is preferred because every site has it."""
import io, json, os, re, sys, threading, time, urllib.error, urllib.parse, urllib.request, numpy as np, yaml, av
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
SRC, OUT = sys.argv[1], os.path.join(os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")), "real"); BASE = "https://huggingface.co/datasets/RoboArena/DataDump_07-17-2026/resolve/main/"; AT = (0, 50, 150); LIMIT = 4.8e9
SITES = dict(frodobots="frodo", berkeley="berk|bekel|ucb|bair", austin="austin|ut ", montreal="montr|udem|mila", yonsei="yonsei", upenn="penn", stanford="stanf", nvidia="nvidia", washington="wash|uw"); POLICIES = "pi0_droid paligemma_fast_droid paligemma_fast_specialist_droid paligemma_vq_droid paligemma_diffusion_droid pi0_fast_droid paligemma_binning_droid pi05_droid".split()
for d in ("first", "later"): os.makedirs(f"{OUT}/{d}", exist_ok=True)


def attempts():
    size = {t["path"]: t["size"] for t in json.load(open(f"{SRC}/tree.json")) if t["type"] == "file"}; by = {}; rows = []
    for p in size:
        if p.count("/") == 3: by.setdefault(tuple(p.split("/")[1:3]), []).append(p)
    for session, y in json.load(open(f"{SRC}/metas.json")).items():
        y = yaml.safe_load(y); site = next((k for k, p in SITES.items() if re.search(p, str(y.get("evaluation_location")).lower())), None)
        for slot, p in (y.get("policies") or {}).items():
            f = sorted((q for q in by.get((session, f"{slot}_{p['policy_name']}"), []) if q.endswith(("_video_left.mp4", "_video_right.mp4"))), key=lambda q: "_left" not in q)
            if site and p["policy_name"] in POLICIES and f: rows.append(dict(session=session, site=site, policy=p["policy_name"], text=y.get("language_instruction"), when=str(y.get("session_creation_timestamp")), camera="left" if "_left" in f[0] else "right", ok=int(p["binary_success"]), partial=p.get("partial_success"), steps=p.get("duration"), bytes=size[f[0]], file=f[0]))
    s = sorted({r["session"] for r in rows if r["site"] == "frodobots"}); keep = set(np.random.default_rng(0).choice(s, min(len(s), 560), replace=False)); return sorted((r for r in rows if r["site"] != "frodobots" or r["session"] in keep), key=lambda r: r["file"])


rows = attempts(); total = sum(r["bytes"] for r in rows); print(len(rows), "attempts,", round(total / 1e9, 2), "GB", flush=True); assert total < LIMIT
json.dump([{k: r[k] for k in ("session", "site", "policy", "text", "when", "camera")} for r in rows], open(f"{OUT}/inputs.json", "w")); json.dump([{k: r[k] for k in ("ok", "partial", "steps", "bytes")} for r in rows], open(f"{OUT}/truth.json", "w"))
gate, nxt, done, failed = threading.Lock(), [0.0], [0], []


def get(i):
    if os.path.exists(f"{OUT}/later/{i}.npz"): return
    for _ in range(8):
        with gate: wait = max(0, nxt[0] - time.time()); nxt[0] = max(nxt[0], time.time()) + .30
        time.sleep(wait)
        try: b = urllib.request.urlopen(urllib.request.Request(BASE + urllib.parse.quote(rows[i]["file"]), headers={"User-Agent": "python-urllib"}), timeout=60).read(); break
        except urllib.error.HTTPError as e:
            if e.code == 429:                                                              # asked to slow down: wait as long as the site says
                with gate: nxt[0] = max(nxt[0], time.time() + float(e.headers.get("Retry-After") or 60))
            else: time.sleep(5)
        except Exception: time.sleep(5)
    else: failed.append(i); return
    f = {}; last = None
    with av.open(io.BytesIO(b)) as c:
        c.streams.video[0].thread_type = "NONE"
        for n, x in enumerate(c.decode(video=0)):
            last = x
            if n in AT: f[n] = np.asarray(x.to_image().resize((224, 126), Image.BILINEAR))
    end = np.asarray(last.to_image().resize((224, 126), Image.BILINEAR)); Image.fromarray(f[0]).save(f"{OUT}/first/{i}.png"); np.savez_compressed(f"{OUT}/later/{i}.tmp.npz", x=np.stack([f.get(50, end), f.get(150, end), end])); os.replace(f"{OUT}/later/{i}.tmp.npz", f"{OUT}/later/{i}.npz"); done[0] += 1
    if done[0] % 500 == 0: print(done[0], "done", len(failed), "failed", flush=True)


with ThreadPoolExecutor(6) as ex: list(ex.map(get, range(len(rows))))
print("finished", done[0], "failed", len(failed), failed[:20])
