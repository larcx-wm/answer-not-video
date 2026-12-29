"""real.py practice      picks every setting on FrodoBots (held out as if it were new) and writes choices_real.json
real.py test          round 2b: holds out the other sites one at a time with those settings, and writes results/round2b_real.json

Real attempts by robot policies (RoboArena). Before an attempt a method knows the first picture, the instruction and which policy will run.
Local attempts: two from each of the earliest sessions at the held-out site, until there are 50 or 100. All sessions after those are scored.
World model: a small network that forecasts the DINOv2 codes of three later frames, trained on the other sites without labels. It is not the world model of round 1.
direct    odds from the first picture and the instruction, learned from the other sites' labels: a straight line on top of the policy's own average
twin      the same line, which also gets the forecast. The forecast is the only difference
ceiling   the same line, which gets the real later pictures. No forecast can do better than this, so it says how much there is to win
Outcomes: "less than half done" as one judge scored it (decides), and success. On FrodoBots even the real later pictures hardly help to tell success."""
import os, sys, json, itertools, warnings, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import t as student
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
import local; torch.set_default_dtype(torch.float32); warnings.filterwarnings("ignore")
R = os.path.join(os.environ["RUN"], "real"); HERE = os.path.dirname(os.path.abspath(__file__)); torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
I, U = json.load(open(f"{R}/inputs.json")), json.load(open(f"{R}/truth.json")); first, later = np.load(f"{R}/first.npy"), np.load(f"{R}/later.npy"); site = np.array([x["site"] for x in I]); FAIL = np.stack([[1 - x["ok"] for x in U], [float((x["partial"] or 0) < .5) for x in U]]).astype(float)
TEST = ["berkeley", "austin", "montreal", "yonsei", "upenn", "stanford", "nvidia"]; POL = sorted({x["policy"] for x in I}); SEEDS = (0, 1, 2); PC, NS = 64, (50, 100); logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def gpc(*a):
    torch.set_default_dtype(torch.float64)
    try: return local.gpc(*a)
    finally: torch.set_default_dtype(torch.float32)


class Net(nn.Module):
    def __init__(s, d, o, h=256): super().__init__(); s.f = nn.Sequential(nn.Dropout(.1), nn.Linear(d, h), nn.GELU(), nn.Dropout(.2), nn.Linear(h, h), nn.GELU(), nn.Dropout(.2), nn.Linear(h, o))
    def forward(s, x): return s.f(x)


def fit(X, Y, groups, seed, kind, ask, steps=1500):
    """Small network, stopped at the best moment on a tenth of the training sessions. kind: odds or codes."""
    torch.manual_seed(seed); g = np.unique(groups); v = np.isin(groups, np.random.default_rng(seed).permutation(g)[:len(g) // 10]); T = lambda a: torch.tensor(a, dtype=torch.float32); X, Y, V = T(X), T(Y), torch.from_numpy(v); tr = (~V).nonzero()[:, 0]; net = Net(X.shape[1], Y.shape[1]); o = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05); lossf = F.binary_cross_entropy_with_logits if kind == "odds" else F.mse_loss; best = 9e9
    for it in range(1, steps + 1):
        i = tr[torch.randint(len(tr), (256,))]; l = lossf(net(X[i]), Y[i]); o.zero_grad(); l.backward(); o.step()
        if it % 50 == 0:
            net.eval()
            with torch.no_grad(): u = lossf(net(X[V]), Y[V]).item()
            if u < best: best = u; keep = {k: a.clone() for k, a in net.state_dict().items()}
            net.train()
    net.load_state_dict(keep); net.eval()
    with torch.no_grad(): return [net(T(a)).numpy() for a in ask]


LAM = (300, 1000, 3000, 10000)
def lean(A, off, y, lam, B, offq):
    """A straight line on top of given log-odds, with its weights pulled to zero. off, offq: log-odds of the policy's average for the training and asked attempts."""
    sg = lambda e: 1 / (1 + np.exp(-e))
    def f(w): e = A @ w[:-1] + w[-1] + off; return (np.logaddexp(0, e) - y * e).sum() + .5 * lam * (w[:-1] ** 2).sum(), np.r_[A.T @ (sg(e) - y) + lam * w[:-1], (sg(e) - y).sum()]
    w = minimize(f, np.zeros(A.shape[1] + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=200)).x; return B @ w[:-1] + w[-1] + offq


def held_out(h, seed):
    """Everything that is learned with site h left out. Returns inputs, forecasts and the direct networks' log-odds for every attempt at h."""
    tr, te = np.flatnonzero(site != h), np.flatnonzero(site == h); te = te[np.argsort([I[i]["when"] + I[i]["session"] for i in te], kind="stable")]; ses = np.array([x["session"] for x in I])
    f = np.concatenate([first[tr], later[tr].reshape(-1, 768)]); m = f.mean(0); w, V = np.linalg.eigh(np.cov((f - m).T)); V = V[:, ::-1][:, :PC] / np.sqrt(w[::-1][:PC]); pc = lambda a: (a - m) @ V
    text = TfidfVectorizer(ngram_range=(1, 2), min_df=3).fit([I[i]["text"] or "" for i in tr]); svd = TruncatedSVD(32, random_state=0).fit(text.transform([I[i]["text"] or "" for i in tr])); words = lambda i: 5 * svd.transform(text.transform([I[k]["text"] or "" for k in i])); pol = lambda i: 2. * np.eye(len(POL))[[POL.index(I[k]["policy"]) for k in i]]
    look = lambda i: np.concatenate([pc(first[i]), words(i), pol(i)], 1); X, XQ = look(tr), look(te); L, LQ = pc(later[tr]).reshape(len(tr), -1), pc(later[te]).reshape(len(te), -1)
    g = np.random.default_rng(1000 + seed); other = np.array([g.choice(np.flatnonzero(ses[te] != s)) for s in ses[te]]); XW = XQ.copy(); XW[:, :PC] = XQ[other, :PC]                            # control: the first picture of another session at the same site
    a, aq, aw = fit(X, L - np.tile(X[:, :PC], 3), ses[tr], seed, "codes", (X, XQ, XW)); base = lambda x: np.tile(x[:, :PC], 3); A, AQ, AW = a + base(X), aq + base(XQ), aw + base(XW)
    d, = fit(X, FAIL[:, tr].T, ses[tr], seed, "odds", (XQ,)); e, = fit(np.concatenate([X, A], 1), FAIL[:, tr].T, ses[tr], seed, "odds", (np.concatenate([XQ, AQ], 1),)); missed = ((AQ - LQ) ** 2).mean() / ((base(XQ) - LQ) ** 2).mean()
    rate = FAIL[:, tr].mean(1); p = pol(tr) > 0; byp = np.stack([(FAIL[u][tr] @ p + 20 * rate[u]) / (p.sum(0) + 20) for u in (0, 1)]); which, whichq = (pol(tr) > 0).argmax(1), (pol(te) > 0).argmax(1); nw = PC + 32; sl = L.std(0) + 1e-6; line = {}
    for u in (0, 1):
        off, offq = logit(byp[u])[which], logit(byp[u])[whichq]
        for lam in LAM:
            for m, B, BQ in (("direct", X[:, :0], XQ[:, :0]), ("twin", A / sl, AQ / sl), ("twin_swapped", A / sl, AW / sl), ("ceiling", L / sl, LQ / sl)): line[m, u, lam] = lean(np.concatenate([X[:, :nw], B], 1).astype(float), off, FAIL[u][tr], lam, np.concatenate([XQ[:, :nw], BQ], 1).astype(float), offq)
    return dict(line=line, te=te, ses=ses[te], tr_ses=ses[tr], X=X, XQ=XQ, L=L, LQ=LQ, A=A, AQ=AQ, AW=AW, direct_net=d.T, twin_net=e.T, policy=logit(byp[:, (pol(te) > 0).argmax(1)]), rate=rate, missed=missed)


GRID = [(k, a, l) for k in (8, 24) for a in (.5, 1, 2) for l in (None, 1.5, 3)]; PL = [(0, 0), (.15, .3), (.3, .6), (.5, 1.), (1, 2)]; PULL = [(k,) for k in (5, 10, 20, 40, 80, 160, 320, 640, 1e6)]; LINE = [(l, *p) for l in LAM for p in PL]
LINES, BIG = ("direct", "twin", "twin_swapped", "ceiling"), ("policy", "direct_net", "twin_net"); RIVAL, WORLD = ("rate", "small", "self"), ("ahead", "ahead_seen")
def answers(H, seed, u, n, want):
    """Odds of failure for the scored attempts, for every asked setting of every method."""
    s = H["ses"]; g = np.random.default_rng(0); loc, used = [], []
    for q in dict.fromkeys(s):                                                                                                                                                 # two attempts from each of the earliest sessions, so that 50 attempts mean at least 25 scenes at every site
        if len(loc) >= n: break
        loc += sorted(g.permutation(np.flatnonzero(s == q))[:2]); used.append(q)
    loc, ask = np.array(loc), np.flatnonzero(~np.isin(s, used)); y = FAIL[u][H["te"]]; yl = y[loc][None]; base = H["rate"][u]; out = {}; low = lambda tr, k, *x: local.squash(tr, *x, k=k); one = lambda a: np.asarray(a, float)[None]
    for m, cs in want.items():
        for c in cs:
            if m == "rate": p = np.full(len(ask), (yl.sum() + c[0] * base) / (len(loc) + c[0]))
            elif m in LINES: v = H["line"][m, u, c[0]]; p = local.platt(v[loc][None], yl, v[ask][None], *c[1:])[0]
            elif m in BIG: v = H[m][u]; p = local.platt(v[loc][None], yl, v[ask][None], *c)[0]
            elif m == "self":                                                                                                                                                  # label the logs yourself: read endings with the local labels, label the other sites, train a network
                k, a, l, pa, pb = c; q, w = low(H["L"], k, H["LQ"][loc], H["L"]); g = gpc(one(q), yl, one(w), base, a, l)[0]; v = fit(H["X"], g[:, None], H["tr_ses"], seed, "odds", (H["XQ"],), 800)[0][:, 0]; p = local.platt(v[loc][None], yl, v[ask][None], pa, pb)[0]
            else:
                k, a, l = c; pol = lambda i: H["XQ"][i][:, -len(POL):]
                if m == "small": q, w = low(H["X"], k, H["XQ"][loc], H["XQ"][ask])
                else: q, w = low(H["L"], k, H["LQ"][loc] if m == "ahead_seen" else H["AQ"][loc], H["AW" if m == "swapped" else "AQ"][ask])
                p = gpc(one(np.concatenate([q, pol(loc)], 1)), yl, one(np.concatenate([w, pol(ask)], 1)), base, a, l)[0]
            out[m, c] = p
    return out, y[ask]


if __name__ == "__main__":
    what = sys.argv[1]; cf = f"{HERE}/choices_real.json"; out = f"{HERE}/../results/round2b_real.json"; names = ("success", "less than half done")
    if what == "practice":
        H = {k: held_out("frodobots", k) for k in SEEDS}; ch = {}; print("later frames missed, as a share of 'nothing changes': %.3f" % np.mean([H[k]["missed"] for k in SEEDS]))
        for u, n in itertools.product((0, 1), NS):
            want = dict(rate=PULL, policy=PL, direct=LINE, twin=LINE, ceiling=LINE, direct_net=PL, twin_net=PL, small=GRID, ahead=GRID, ahead_seen=GRID); sc, all_sc = {}, {}
            for k in SEEDS:
                o, y = answers(H[k], k, u, n, want)
                for c, p in o.items(): all_sc.setdefault(c, []).append(((p - y) ** 2).mean())
            for m in want: c = min((c for q, c in all_sc if q == m), key=lambda c: np.mean(all_sc[m, c])); ch[f"{u}|{m}|{n}"] = c; sc[m] = np.mean(all_sc[m, c])
            lab = [(*ch[f"{u}|ahead_seen|{n}"], *p) for p in PL]; o = [answers(H[k], k, u, n, dict(self=lab)) for k in SEEDS]; b = {c: np.mean([((a["self", c] - y) ** 2).mean() for a, y in o]) for c in lab}; ch[f"{u}|self|{n}"] = min(b, key=b.get); sc["self"] = min(b.values()); ch[f"{u}|swapped|{n}"], ch[f"{u}|twin_swapped|{n}"] = ch[f"{u}|ahead|{n}"], ch[f"{u}|twin|{n}"]; ch[f"margin|{u}|{n}"] = round(max((sc["direct"] - sc["ceiling"]) / 4, 1e-4), 5)
            ch[f"pick|{u}|world|{n}"], ch[f"pick|{u}|rival|{n}"] = min(WORLD, key=sc.get), min(RIVAL, key=sc.get); print(names[u], n, "local attempts,", len(y), "scored, least gain that counts", ch[f"margin|{u}|{n}"], ":", {m: round(float(sc[m]), 4) for m in (*want, "self")}, "| chosen:", ch[f"pick|{u}|world|{n}"], "against", ch[f"pick|{u}|rival|{n}"], flush=True)
        json.dump(ch, open(cf, "w"), indent=1); sys.exit()
    from score import guard; commit = guard(out, "Frozen 2b", ("choices_real.json",)); ch = json.load(open(cf)); M = ("rate", "small", "self", "ahead", "ahead_seen", "swapped", "policy", *LINES, "direct_net", "twin_net"); B, P = {}, {}
    for h in TEST:
        for k in SEEDS:
            H = held_out(h, k)
            for u, n in itertools.product((0, 1), NS):
                o, y = answers(H, k, u, n, {m: [tuple(ch[f"{u}|{m}|{n}"])] for m in M})
                for (m, _), p in o.items(): B[f"{u}|{m}|{n}|{h}|{k}"] = float(((p - y) ** 2).mean()); P[f"{u}|{m}|{n}|{h}|{k}"] = [p.round(4).tolist(), y.astype(int).tolist()]
            print(h, k, "scored", len(y), "missed %.3f" % H["missed"], flush=True)
    def beats(a, b, u, n):
        d = np.array([np.mean([B[f"{u}|{b}|{n}|{h}|{k}"] - B[f"{u}|{a}|{n}|{h}|{k}"] for k in SEEDS]) for h in TEST]); half = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5; lo, hi, w = d.mean() - half, d.mean() + half, ch[f"margin|{u}|{n}"]
        return dict(question=names[u], n=n, a=a, b=b, gain=d.mean(), low=lo, high=hi, least=w, sites=dict(zip(TEST, d.tolist())), state="agrees" if lo > 0 and d.mean() >= w else "disagrees" if hi < 0 else "no useful gain" if hi < w else "too weak to say")
    def groups(m, u, n):
        """Honesty: five equal groups of scored attempts, sorted by stated odds."""
        r = []
        for k in SEEDS: p, y = (np.concatenate([P[f"{u}|{m}|{n}|{h}|{k}"][j] for h in TEST]) for j in (0, 1)); r.append([(float(p[i].mean()), float(y[i].mean())) for i in np.array_split(np.argsort(p, kind="stable"), 5)])
        return dict(question=names[u], m=m, n=n, starts=r, gap=float(np.mean([[abs(a - b) for a, b in x] for x in r])))
    w = lambda g, u, n: ch[f"pick|{u}|{g}|{n}"]; d, pa = beats("twin", "direct", 1, 50), beats("twin", "policy", 1, 50); d["note"] = "" if d["state"] != "agrees" or pa["low"] > 0 else "the forecast helps the network, but it was not shown to beat a table of policy averages"
    res = dict(commit=commit, decides=d, decides_policy=pa, forecast_twin=[beats("twin", "direct", u, n) for u in (0, 1) for n in NS], ceiling=[beats("ceiling", "direct", u, n) for u in (0, 1) for n in NS], twin_picture=[beats("twin", "twin_swapped", u, n) for u in (0, 1) for n in NS], networks=[beats("twin_net", "direct_net", u, n) for u in (0, 1) for n in NS], world=[beats(w("world", u, n), w("rival", u, n), u, n) for u in (0, 1) for n in NS], against_policy=[beats(w("world", u, n), "policy", u, n) for u in (0, 1) for n in NS], picture_matters=[beats("ahead", "swapped", u, n) for u in (0, 1) for n in NS], honesty=[groups(m, 1, 50) for m in (w("world", 1, 50), w("rival", 1, 50), "rate", "twin", "direct", "policy")], brier=B, odds=P)
    json.dump(res, open(out, "w")); print(json.dumps({k: v for k, v in res.items() if k not in ("brier", "odds")}, indent=1))
