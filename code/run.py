"""run.py <train|practice|test|physics|looks>      starts the jobs of one step in the right order, four at a time with one thread each
train      everything that is trained, and the codes of the training and practice recordings
<split>    codes, DINOv2 features, network outputs and the ordinary methods for that split. Recordings come from gen.py, scores from score.py.
A job that has finished leaves <name>.done in $RUN/log and is not run again."""
import os, sys, time, subprocess
RUN = os.environ["RUN"]; HERE = os.path.dirname(os.path.abspath(__file__)); LOG = f"{RUN}/log"; os.makedirs(LOG, exist_ok=True); SLOTS = int(os.environ.get("SLOTS", 4)); J = {}
def job(name, cmd, *needs): J[name] = (cmd, needs)
what = sys.argv[1]
if what == "train":
    for s in (0, 1, 2): job(f"eye_{s}", f"train.py eye {s}")
    for s in (0, 1, 2):
        for q in ("train", "practice"): job(f"z_{q}_{s}", f"train.py codes {s} z_{q}", f"eye_{s}"); job(f"x_{q}_{s}", f"train.py codes {s} x_{q}", f"pixels_{s}")
        z, x = (f"z_train_{s}", f"z_practice_{s}"), (f"x_train_{s}", f"x_practice_{s}"); job(f"memory_{s}", f"train.py memory {s}", *z); job(f"pixels_{s}", f"train.py pixels {s}")
        job(f"wmf_{s}", f"train.py direct {s} wmf", f"memory_{s}"); job(f"wm_{s}", f"train.py direct {s} wm", *z); job(f"own_{s}", f"train.py direct {s} own", *x); job(f"both_{s}", f"train.py direct {s} both", *z, *x); job(f"head_{s}", f"train.py head {s}", f"memory_{s}"); job(f"hand_{s}", f"train.py direct {s} hand")
    job("dino_train", "dino.py train"); job("dino_practice", "dino.py practice")
else:
    for s in (0, 1, 2):
        for c in "zx" if what != "practice" else "": job(f"{c}_{what}_{s}", f"train.py codes {s} {c}_{what}")
        ready = [] if what == "practice" else [f"z_{what}_{s}", f"x_{what}_{s}"]; job(f"look_{what}_{s}", f"look.py {what} {s}", *ready); job(f"auto_{what}_{s}", f"auto.py {what} {s}", f"look_{what}_{s}")
    job(f"engineer_{what}", f"engineer.py {what}", *([] if what == "practice" else [f"z_{what}_{s}" for s in (0, 1, 2)]))
    if what != "practice": job(f"dino_{what}", f"dino.py {what}")
done = lambda n: os.path.exists(f"{LOG}/{n}.done"); going = {}; bad = set(); elsewhere = [e for e in os.environ.get("ELSEWHERE", "").split(",") if e]      # ELSEWHERE: jobs already started by hand; they count as busy until their .done file appears
while True:
    for n, p in list(going.items()):
        if p.poll() is not None:
            del going[n]; print(time.strftime("%H:%M"), n, "done" if p.returncode == 0 else "FAILED", flush=True)
            if p.returncode == 0: open(f"{LOG}/{n}.done", "w").close()
            else: bad.add(n)
    busy = len(going) + sum(not done(e) for e in elsewhere); wait = [n for n in J if not done(n) and n not in going and n not in bad and n not in elsewhere]
    for n in wait:
        if busy < SLOTS and all(done(k) for k in J[n][1]): going[n] = subprocess.Popen([sys.executable, "-W", "ignore", *J[n][0].split()], cwd=HERE, stdout=open(f"{LOG}/{n}.log", "w"), stderr=subprocess.STDOUT, env={**os.environ, "OMP_NUM_THREADS": "1"}); busy += 1
    if not going and not any(not done(e) for e in elsewhere): break
    time.sleep(2)
left = [n for n in J if not done(n)]; print("all done" if not left else f"not finished: {left}"); sys.exit(bool(left))
