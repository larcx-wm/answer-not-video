"""afterwards.py <json to write> <raw file> [more raw files]
Numbers that were NOT in the frozen plan. They were thought of after round 1 was scored, only to put the result in plain words. They decide nothing.

1. Call a person: at every site the robot hands the fifth of the grabs with the highest stated odds to a person. Which share of all failures were among them?
   For comparison: handing over at random, and knowing the true odds.
2. How far the stated odds are from the true odds on an average grab, in points of 100. The 40 redraws have some noise of their own, so even perfect odds would not reach 0: that part is printed as "noise"."""
import sys, os, json, numpy as np
from marks import Marks
WHO = ("auto_ahead", "auto_ownmem", "auto_own", "dino_full", "hand", "rate", "direct_own", "direct_ownf", "site_aim"); FIFTH = .2; r = {}
for path in sys.argv[2:]:
    M = Marks(path); o = M.D["A"].astype(float); k = int(FIFTH * o.shape[1]); ties = np.random.default_rng(0).random(o.shape) * 1e-6; every = o.sum(1); q = {}
    def caught(p): top = np.argsort(-(p + ties), 1)[:, :k]; return np.take_along_axis(o, top, 1).sum(1)
    def share(c): b = M.W @ c / (M.W @ every); return [float(c.sum() / every.sum()), *(float(x) for x in np.quantile(b, (.025, .975)))]
    for m in WHO:
        P = [p for s in M.seeds for p in M.odds(m, 50, s)]; c = np.mean([caught(p) for p in P], 0); q[m] = dict(caught=share(c), points_off=float(100 * np.mean([np.abs(p - o).mean() for p in P])))
    q["random"] = dict(caught=[FIFTH] * 3); q["true odds"] = dict(caught=share(caught(o)), note="flattered a little: the same 40 redraws rank the grabs and count the failures")
    a, b = (np.mean([caught(p) for s in M.seeds for p in M.odds(m, 50, s)], 0) for m in ("auto_ahead", "auto_ownmem")); d = M.W @ (a - b) / (M.W @ every); q["auto_ahead minus auto_ownmem"] = [float((a - b).sum() / every.sum()), *(float(x) for x in np.quantile(d, (.025, .975)))]
    q["noise in points"] = float(100 * np.sqrt(2 / np.pi) * np.sqrt(o * (1 - o) / 39).mean()); r[os.path.basename(path)] = q; print("\n" + path)
    for m, v in q.items(): print(f"  {m:32s}", " ".join(f"{100 * x:5.1f}%" for x in (v["caught"] if isinstance(v, dict) else v)) if not isinstance(v, float) else f"{v:.1f}", f"  {v['points_off']:.1f} points off" if isinstance(v, dict) and "points_off" in v else "")
json.dump(r, open(sys.argv[1], "w"), indent=1)
