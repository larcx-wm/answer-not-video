"""Makes the recordings.   gen.py <train|practice|test> <sites> <attempts per site> <scored grabs per site> [wide]
Every attempt: picture before, after closing and at the end, the plan, and whether it failed. Scored grabs also get their true odds (40 redraws).
Everything about scored grabs that a method may not see goes into a separate truth file."""
import sys, os, time, numpy as np
from multiprocessing import Pool
import sim, film
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); SEED = dict(train=1_000_000, practice=2_000_000, test=3_000_000, train2=4_000_000, practice2=5_000_000, test2=6_000_000)
F = None


def hand(sc, p):
    """What a careful engineer would work out from exact geometry: how far off centre, how wide the thing is where the fingers close, and so on."""
    c, s = np.cos(sc["yaw"]), np.sin(sc["yaw"]); dx, dy = p[:2] - sc["pos"]; off, along = c * dx + s * dy, -s * dx + c * dy; a = (p[2] - sc["yaw"] + np.pi / 2) % np.pi - np.pi / 2; S, k, h = sc["size"], sc["kind"], sc["head"]
    hw = S[0]; hl = S[1] if k in (0, 2, 3, 4) else S[0]; wide = abs(np.cos(a)) * hw + abs(np.sin(a)) * hl; top = sim.height(sc); com = 0.0
    if k == 4: v0, v1 = S[0] * S[1] * S[2], 2.2 * h[0] * h[1] * h[2]; com = v1 * (S[1] + h[1]) / (v0 + v1)
    return np.r_[off, along, abs(along - com), abs(a), np.sin(a) ** 2, wide, .042 - wide - abs(off), top, p[3] / top, sim.tip(sc, p), p[4], p[5], sim.vol(sc) * 1e4, p[4] / (sim.vol(sc) * 1e4), hw, hl, np.eye(5)[k]]


def site_job(a):
    global F
    if F is None: F = film.Film()
    seed, NA, NQ, wide, draws = a; r = np.random.default_rng(seed); st = sim.new_site(r, wide); n = NA + NQ; o = dict(img=np.empty((n, 3, 64, 64, 3), np.uint8), plan=np.empty((n, 6), np.float32), hand=np.empty((n, 21), np.float32), fail=np.empty(n, bool), tilt=np.empty(n, np.float32), odds=np.full((n, 2), np.nan, np.float32), bad=0)
    i = 0
    while i < n:
        sc = sim.new_scene(r, st); p = sim.new_plan(r, sc); b, m, e, h, t, bad = sim.grab(sc, p, sim.new_hidden(r, st))
        if bad: o["bad"] += 1; continue
        F.set(st, sc); o["img"][i] = [F(b), F(m), F(e)]; o["plan"][i] = p; o["hand"][i] = hand(sc, p); o["fail"][i] = not h; o["tilt"][i] = t
        if i >= NA: o["odds"][i] = sim.odds(sc, p, st, r, draws)
        i += 1
    o["site"] = np.r_[st["mu"], st["dens"], st["grip"], st["bias"], st["shake"], st["light"]].astype(np.float32); return o


if __name__ == "__main__":
    which, S, NA, NQ = sys.argv[1], *map(int, sys.argv[2:5]); wide = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0; os.makedirs(RUN, exist_ok=True); t0 = time.time()
    img = np.lib.format.open_memmap(f"{RUN}/{which}_img.npy", "w+", np.uint8, (S, NA + NQ, 3, 64, 64, 3)); K = {k: [] for k in ("plan", "hand", "fail", "tilt", "odds", "site", "bad")}
    with Pool(int(os.environ.get("JOBS", os.cpu_count() or 4))) as P:
        for i, o in enumerate(P.imap(site_job, [(SEED[which] + s, NA, NQ, wide, 40) for s in range(S)])):
            img[i] = o["img"]
            for k in K: K[k].append(o[k])
    img.flush(); K = {k: np.stack(v) for k, v in K.items()}
    if NQ:                                                                                # seal: the pictures after a scored grab, its outcome and its true odds
        np.savez(f"{RUN}/{which}_truth.npz", fail=K["fail"][:, NA:], tilt=K["tilt"][:, NA:], odds=K["odds"][:, NA:], site=K["site"]); img[:, NA:, 1:] = 0; img.flush()
    np.savez(f"{RUN}/{which}.npz", plan=K["plan"], hand=K["hand"], fail=K["fail"][:, :NA], tilt=K["tilt"][:, :NA], NA=NA, NQ=NQ); print(which, S, "sites", f"{time.time()-t0:.0f}s", "broken runs thrown away", K["bad"].sum(), "local failure rate %.3f" % K["fail"][:, :NA].mean())
