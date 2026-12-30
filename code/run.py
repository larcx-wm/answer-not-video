"""run.py <train|practice|test|physics|looks>      starts the jobs of one step in the right order, four at a time with one thread each
train      everything that is trained, and the codes of the training and practice recordings
<split>    codes, network outputs and the ordinary methods for that split. Recordings come from gen.py, scores from score.py.
A job that has finished leaves <name>.done in $RUN/log and is not run again."""
import os, sys, time, subprocess
RUN = os.environ["RUN"]; HERE = os.path.dirname(os.path.abspath(__file__)); LOG = f"{RUN}/log"; os.makedirs(LOG, exist_ok=True); SLOTS = int(os.environ.get("SLOTS", 4)); J = {}
def job(name, cmd, *needs): J[name] = (cmd, needs)
what = sys.argv[1]
PARTS = 4                                                  # the DINOv2 codes of the training pictures are made in four parts
if what == "train":
    for k in range(PARTS): job(f"dino_all_train_{k}", f"dino.py train all {k} {PARTS}")
    job("dino_all_practice", "dino.py practice all"); dino = [f"dino_all_train_{k}" for k in range(PARTS)] + ["dino_all_practice"]
    for s in (0, 1, 2): job(f"eye_{s}", f"train.py eye {s}")
    for s in (0, 1, 2): job(f"pixels_{s}", f"train.py pixels {s}")
    for s in (0, 1, 2):
        for q in ("train", "practice"): job(f"z_{q}_{s}", f"train.py codes {s} z_{q}", f"eye_{s}", *dino); job(f"x_{q}_{s}", f"train.py codes {s} x_{q}", f"pixels_{s}")
        z, x, m = [f"z_train_{s}", f"z_practice_{s}"], [f"x_train_{s}", f"x_practice_{s}"], [f"memory_{s}{h}" for h in ("", "a", "b")]
        for h in ("", "a", "b"): job(f"memory_{s}{h}", f"train.py memory {s} {h}", *z)
        job(f"table_{s}", f"fused.py table {s}", *m); job(f"wm_{s}", f"train.py direct {s} wm", *z); job(f"wmf_{s}", f"train.py direct {s} wmf", *m); job(f"head_{s}", f"train.py head {s}", *m); job(f"hand_{s}", f"train.py direct {s} hand"); job(f"own_{s}", f"train.py direct {s} own", *x); job(f"ownf_{s}", f"train.py direct {s} ownf", *x, *m); job(f"both_{s}", f"train.py direct {s} both", *x, *z)
    job("dino_train", "dino.py train"); job("dino_practice", "dino.py practice")
else:
    new = what != "practice"                               # the practice codes were already made in the training step
    if new: job(f"dino_{what}", f"dino.py {what}"); job(f"dino_all_{what}", f"dino.py {what} all")
    for s in (0, 1, 2):
        codes = []
        if new:
            for c in "zx": job(f"{c}_{what}_{s}", f"train.py codes {s} {c}_{what}", f"dino_all_{what}"); codes.append(f"{c}_{what}_{s}")
        job(f"look_{what}_{s}", f"look.py {what} {s}", *codes); job(f"auto_{what}_{s}", f"auto.py {what} {s}", f"look_{what}_{s}")
    own = [f"_{n}" for n in (14000, 7000, 3500, 1750)] if not new else [""]                 # the rival with its own eye: four lengths on the practice sites, elsewhere the chosen one
    for n in own:
        for s in (0, 1, 2): job(f"autoeye_{what}_{s}{n}", f"train.py autoeye {s} {what} {n[1:]}", f"auto_{what}_0")
    job(f"auto_own_{what}", f"auto.py {what} 0 own", *[f"autoeye_{what}_{s}{n}" for s in (0, 1, 2) for n in own])
    fused = ["_14000", "_7000", "_3500"] if not new else [""]                              # the pair with the same eye, with and without the forecast: the two lengths that did best for that rival, and 3,500 because one of the pair did best with 7,000
    for n in fused:
        for r in (0, 1, 2): job(f"fused_{what}_{r}{n}", f"fused.py {what} {r} {n[1:]}", f"auto_{what}_0", *[f"look_{what}_{s}" for s in (0, 1, 2)])
    job(f"auto_fused_{what}", f"fused.py {what} collect", *[f"fused_{what}_{r}{n}" for r in (0, 1, 2) for n in fused])
    job(f"engineer_{what}", f"engineer.py {what}", *([f"z_{what}_{s}" for s in (0, 1, 2)] if new else []))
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
