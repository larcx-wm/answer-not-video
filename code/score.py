"""score.py practice     tries every setting on the practice sites, writes choices.json (settings, and one named winner per group) and a rehearsal file
score.py test         uses those choices once on the sealed test sites and writes results/round1_raw.npz. Also physics and looks (round 2a).
Refuses to open sealed sites unless the plan is frozen, everything is committed and no result exists yet. marks.py works out the pass marks.

Score: the Brier score a method would get on average over fresh tries of the same grab, (p - m)^2 + m (1 - m), where p is the stated odds and m the share of 40
redraws that failed. The noise in m cancels exactly in this formula. Lower is better.
Question A: does the grab fail? Question B: dropped, or tilted more than 20 degrees? B is labelled only at the local site, never at the other sites."""
import os, sys, json, time, hashlib, subprocess, numpy as np
from concurrent.futures import ProcessPoolExecutor
from local import gpc, platt, rate, plan_np, squash
from look import NS, NA, pick
RUN = os.environ.get("RUN", os.path.expanduser("~/larcx-wm/_run/answer-not-video")); HERE = os.path.dirname(os.path.abspath(__file__)); SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]; DW = 128
sg = lambda x: 1 / (1 + np.exp(-np.clip(x, -30, 30)))
def brier(p, o): return ((p - o) ** 2 + o * (1 - o)).mean(1)

GRID = [(amp, ls) for amp in (.5, 1, 2, 4) for ls in (None, .7, 1.5, 3)]; KS = (3, 6, 12, 24, 48, None); PLATT = [(0, 0), (.15, .3), (.3, .6), (.5, 1.), (1, 2)]; PULL = (0, 2, 5, 10, 20, 40, 1e6)
FEW = dict(hand=[None], plan=[None], dino_crop=KS, dino_full=KS, now=KS, ahead=KS, ahead_end=KS, ahead_plan=KS, ahead_seen=KS, ahead_seen_end=KS, ahead_seen_dino=KS, ahead_nomem=KS)       # small classifiers on local labels
BIG = ["pixels", "direct_own", "direct_wm", "direct_both", "direct_own_nomem", "direct_wm_nomem", "direct_both_nomem", "direct_hand", "direct_wmf", "direct_ownf", "head_ahead", "head_all", "head_ahead_nomem", "head_all_nomem", "auto", "auto_plan", "auto_own", "auto_mem", "auto_ahead", "auto_ownmem", "auto_ownahead", "trees", "trees_aim"]   # networks and trees, corrected with two numbers
READY = ["site", "site_aim", "site_dials", "site_z"]                                                                                                    # already use the local labels themselves
ONE = ("hand", "plan", "auto_own", "dino_crop", "dino_full", "trees", "trees_aim", "site", "site_aim", "site_dials", "rate")                                                  # do not depend on a world model
WORLD = ["ahead", "ahead_end", "ahead_plan", "ahead_seen", "ahead_seen_end", "ahead_seen_dino", "auto_ahead", "auto_ownahead"]; SMALL = ["rate", "plan", "now", "dino_full", "dino_crop"]; SELF = ["auto", "auto_plan", "auto_own", "auto_mem", "auto_ownmem"]; DIRECT = ["pixels", "direct_own", "direct_wm", "direct_both", "direct_own_nomem", "direct_wm_nomem", "direct_both_nomem", "site_z"]
GROUPS = dict(A=dict(world=WORLD, small=SMALL, rival=SMALL + SELF, direct=DIRECT, fused=["direct_wmf", "direct_ownf"], plain=[m for m in SMALL if m != "now"] + ["auto_plan", "auto_own"], reader=["direct_wmf", "direct_ownf", "head_ahead", "head_all", "head_ahead_nomem", "head_all_nomem"], engineer=["direct_hand", "trees", "trees_aim", "site", "site_aim", "site_dials"]),
              B=dict(world=WORLD, small=SMALL, rival=SMALL + SELF + [m for m in DIRECT if m != "site_z"], self=SELF, direct=[m for m in DIRECT if m != "site_z"]))
methods = lambda u: [m for m in [*FEW, *BIG, *READY] if u == "A" or m in [*WORLD, *SMALL, "hand", "ahead_nomem", *SELF, *DIRECT, "direct_wmf"] and m != "site_z"]


def outcomes(D): return dict(A=D["fail"].astype(float), B=(D["fail"] | (D["tilt"] > 20)).astype(float))
def inputs(q, seed, m, n, r, k, D):
    """What a small classifier sees: (local attempts, scored grabs), scaled with the other sites' recordings."""
    S = len(D["plan"]); j = pick(S, n, r); i = np.arange(S)[:, None]; TR = np.load(f"{RUN}/train.npz"); P, TP = plan_np(D["plan"]), plan_np(TR["plan"]).reshape(-1, 8); sub = np.random.default_rng(0).permutation(len(TP))[:8000]; pa, pb = squash(TP, P[i, j], P[:, NA:]); plus = lambda a, b: (np.concatenate([a, pa], -1), np.concatenate([b, pb], -1))
    if m == "plan": return pa, pb
    if m == "hand": return squash(TR["hand"].reshape(-1, 21)[sub].astype(float), D["hand"][i, j].astype(float), D["hand"][:, NA:].astype(float))
    if m.startswith("dino"): z = np.load(f"{RUN}/{m}_{q}.npy").astype(float); return plus(*squash(np.load(f"{RUN}/{m}_train.npy").astype(float), z[i, j], z[:, NA:], k=k))
    z = np.load(f"{RUN}/z_{q}_s{seed}.npy", mmap_mode="r"); zt = np.load(f"{RUN}/z_train_s{seed}.npy", mmap_mode="r")[0].reshape(-1, 3, DW)[np.sort(sub)].astype(float)
    if m == "now": z = np.array(z[:, :, 0], float); return plus(*squash(zt[:, 0], z[i, j], z[:, NA:], k=k))
    L = np.load(f"{RUN}/look_{q}_s{seed}.npz"); after = zt[:, 1:].reshape(-1, 2 * DW)
    if m == "ahead_nomem": a = L["ahead|0"].astype(float); return squash(after, a[i, j], a[:, NA:], k=k)
    l, u, v = L[f"ahead|{n}|{r}|l"].astype(float), L[f"ahead|{n}|{r}|q"].astype(float), L[f"ahead|{n}|{r}|q"].astype(float) + L[f"miss|{n}|{r}"]; seen = np.array(z[:, :NA, 1:], float).reshape(S, NA, 2 * DW)[i, j]             # seen: the real later pictures of the local attempts
    if m == "ahead": return squash(after, l, u, k=k)
    if m == "ahead_end": return squash(after[:, DW:], l[..., DW:], u[..., DW:], k=k)
    if m == "ahead_plan": return plus(*squash(after, l, u, k=k))
    if m == "ahead_seen": return squash(after, seen, v, k=k)                                                                                                    # learn what failing looks like from the real later pictures, then read the forecast
    if m == "ahead_seen_end": return squash(after[:, DW:], seen[..., DW:], v[..., DW:], k=k)
    if m == "ahead_seen_dino": return squash(after[:, DW + 64:], seen[..., DW + 64:], v[..., DW + 64:], k=k)                                                    # the same with the DINOv2 half of the last picture only
    raise KeyError(m)


def logits(q, seed, m, n, r, D, u):
    """Stated log-odds before the two-number correction: (local attempts, scored grabs)."""
    j = pick(len(D["plan"]), n, r); i = np.arange(len(j))[:, None]
    if m.startswith("trees"): E = np.load(f"{RUN}/engineer_{q}.npz"); return E[f"{m}|{n}|{r}|l"], E[f"{m}|{n}|{r}|q"]
    if m.startswith("auto"): A = np.load(f"{RUN}/auto_own_{q}.npz" if m == "auto_own" else f"{RUN}/auto_{'fused_' * m.startswith('auto_own')}{q}_s{seed}.npz"); m += "B" * (u == "B"); return A[f"{m}|{n}|{r}|l"], A[f"{m}|{n}|{r}|q"]
    L = np.load(f"{RUN}/look_{q}_s{seed}.npz")
    if m == "pixels": return L["pixels"][i, j], L["pixels"][:, NA:]
    if m.endswith("_nomem"): a = L[m[:-6] + "|0"]; return a[i, j], a[:, NA:]
    return L[f"{m}|{n}|{r}|l"], L[f"{m}|{n}|{r}|q"]


def job(a):
    """Every asked setting of one method on one pick of local attempts. Returns the odds for the scored grabs."""
    import torch; torch.set_num_threads(1); q, u, seed, m, n, r, cfgs = a; D = np.load(f"{RUN}/{q}.npz"); base = float(np.load(f"{RUN}/train.npz")["fail"].mean()); j = pick(len(D["plan"]), n, r); y = outcomes(D)[u][np.arange(len(j))[:, None], j]; NQ = D["plan"].shape[1] - NA; out = {}
    if m == "rate": out = {c: rate(y, NQ, base, c[0]) for c in cfgs}
    elif m in READY: E = np.load(f"{RUN}/engineer_{q}.npz"); out = {c: sg(E[f"{m}{f'_s{seed}' if m == 'site_z' else ''}|{n}|{r}|q"].astype(float)) for c in cfgs}
    elif m in BIG: l, x = logits(q, seed, m, n, r, D, u); out = {c: platt(l.astype(float), y, x.astype(float), *c) for c in cfgs}
    else:
        for k in sorted({c[0] for c in cfgs}, key=str): X, XQ = inputs(q, seed, m, n, r, k, D); out |= {c: gpc(X, y, XQ, base, c[1], c[2]) for c in cfgs if c[0] == k}
    return (u, m, n, r, seed), {c: v.astype(np.float32) for c, v in out.items()}


def settings(m): return [(k, a, l) for k in FEW[m] for a, l in GRID] if m in FEW else PLATT if m in BIG else [(p,) for p in PULL] if m == "rate" else [()]
def models():
    """The checksum of every trained model in $RUN and of the tables made with them, so that nobody can train them again after freezing without it showing. python -c "import score; open('models.sha256', 'w').write(score.models())" """
    return "".join(f"{hashlib.sha256(open(f'{RUN}/{f}', 'rb').read()).hexdigest()}  {f}\n" for f in sorted(os.listdir(RUN)) if f.endswith(".pt") or f == "dino_pca.npz" or f.startswith("table_s"))
def guard(out, mark="Frozen", choices=("models.sha256", "choices.json", "choices_auto_own.json", "choices_auto_fused.json", *(f"choices_auto_s{k}.json" for k in (0, 1, 2)))):
    """Stops unless the plan is frozen and committed, the choices are the ones of that commit, and these sites were never opened before. Returns the commit."""
    def git(*a):
        r = subprocess.run(["git", "-C", HERE, *a], capture_output=True, text=True)
        if r.returncode: sys.exit(f"git gave no answer: {r.stderr.strip()}")
        return r.stdout.strip()
    git("rev-parse", "HEAD"); frozen = git("log", "--reverse", "--format=%H", f"-S{mark}: 20", "--", "../PLAN.md").split()
    if os.path.exists(out) or git("log", "--all", "--format=%h", "--", os.path.abspath(out)): sys.exit(f"{out} exists or existed: these sites were already opened")
    if not frozen or not any(l.startswith(f"{mark}: 20") for l in open(f"{HERE}/../PLAN.md")): sys.exit(f"the plan has no line '{mark}: 20..'")
    if git("status", "--porcelain", "--", ".", "../PLAN.md"): sys.exit("code, choices or plan are not committed")
    if git("diff", "--name-only", frozen[0], "HEAD", "--", *choices): sys.exit("the choices changed after the plan was frozen")
    if mark == "Frozen" and models() != open(f"{HERE}/models.sha256").read(): sys.exit("the trained models are not the ones of the frozen plan")
    return git("rev-parse", "HEAD")


if __name__ == "__main__":
    q = sys.argv[1]; t0 = time.time(); cf = f"{HERE}/choices.json"; out = f"{RUN}/practice_raw.npz" if q == "practice" else f"{HERE}/../results/{dict(test='round1', physics='round2a_physics', looks='round2a_looks')[q]}_raw.npz"
    if q == "practice" and any(f.startswith("round") and f.endswith("_raw.npz") for f in os.listdir(f"{HERE}/../results")): sys.exit("sealed sites have been opened: the choices can't be made again")
    if q != "practice" and "REHEARSE" in os.environ:                                           # a dry run with dummy models only. It can't use the real ones and never writes to results/
        if {0, 1, 2} & set(SEEDS): sys.exit("a dry run must not use the real models")
        out = f"{RUN}/rehearse_{q}_raw.npz"
    commit = guard(out) if q != "practice" and "REHEARSE" not in os.environ else ""
    ch = {} if q == "practice" else json.load(open(cf)); truth = np.load(f"{RUN}/{q}_truth.npz"); odds = dict(A=truth["odds"][..., 0].astype(float), B=truth["odds"][..., 1].astype(float)); every = {u: methods(u) + ["rate"] for u in "AB"}
    jobs = [(q, u, s, m, n, r, [tuple(ch[f"{u}|{m}|{n}"])] if ch else settings(m)) for u in "AB" for m in every[u] for n, r in NS for s in (SEEDS[:1] if m in ONE else SEEDS)]; jobs.sort(key=lambda j: -j[4]); R = {}
    with ProcessPoolExecutor(int(os.environ.get("JOBS", os.cpu_count() or 4))) as ex:
        for k, v in ex.map(job, jobs): R[k] = v
    print(f"{time.time() - t0:.0f}s, {len(jobs)} fits done")
    if not ch:
        for u in "AB":
            sb = {}; print(f"\nquestion {u}: practice sites, Brier (floor with the true odds known {(odds[u] * (1 - odds[u])).mean() * 40 / 39:.4f})")
            for m in every[u]:
                for n in (50, 100, 250): ks = [k for k in R if k[:3] == (u, m, n)]; sc = {c: np.mean([brier(R[k][c], odds[u]).mean() for k in ks]) for c in R[ks[0]]}; best = min(sc, key=sc.get); ch[f"{u}|{m}|{n}"] = best; sb[m, n] = sc[best]
                print(f"  {m:18s}", "  ".join(f"{sb[m, n]:.4f} {str(ch[f'{u}|{m}|{n}']):18s}" for n in (50, 100, 250)))
            for g, ms in GROUPS[u].items():
                for n in (50, 100, 250): ch[f"pick|{u}|{g}|{n}"] = min(ms, key=lambda m: sb[m, n])
                print(f"  chosen for {g}: ", [ch[f"pick|{u}|{g}|{n}"] for n in (50, 100, 250)])
        json.dump(ch, open(cf, "w"), indent=1)
    raw = {f"{u}|{m}|{n}|{r}|s{s}": v[tuple(ch[f"{u}|{m}|{n}"])].astype(np.float16) for (u, m, n, r, s), v in R.items()}
    for s in SEEDS:
        L = np.load(f"{RUN}/look_{q}_s{s}.npz")
        for n, r in NS: raw[f"A|wrong|{n}|{r}|s{s}"] = sg(L[f"wrong|{n}|{r}|q"]).astype(np.float16); raw[f"A|headraw|{n}|{r}|s{s}"] = sg(L[f"head_ahead|{n}|{r}|q"]).astype(np.float16)      # another site's memory against its own, both uncorrected
    os.makedirs(os.path.dirname(out), exist_ok=True); np.savez_compressed(out, choices=json.dumps(ch), commit=commit, A=odds["A"].astype(np.float32), B=odds["B"].astype(np.float32), fail=truth["fail"], tilt=truth["tilt"].astype(np.float32), **raw); print("saved", out, len(raw))
