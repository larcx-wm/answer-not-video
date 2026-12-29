"""Learners that see only a few local attempts, done for all sites at once, and the exact measurements.
gpc: a Bayesian classifier (Laplace approximation) with a straight-line or a smooth kernel. It starts from the other sites' failure rate and moves only as far as the local attempts justify, so its odds don't run to 0 or 1 on 50 attempts.
platt: the usual two-number correction of stated odds, pulled towards "change nothing"."""
import numpy as np, torch
torch.set_default_dtype(torch.float64)
sig = torch.sigmoid


def gpc(X, y, Xq, base, amp, ls=None, c0=.5):
    """X (B,n,d) y (B,n) Xq (B,m,d) -> odds (B,m). ls None = straight line, else smooth with that length (in units of sqrt(d))."""
    X, y, Xq = map(lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64), (X, y, Xq)); B, n, d = X.shape; mu = float(np.log(base / (1 - base)))
    k = (lambda a, b: c0 ** 2 + amp ** 2 * (a @ b.transpose(1, 2)) / d) if ls is None else (lambda a, b: c0 ** 2 + amp ** 2 * torch.exp(-.5 * torch.cdist(a, b) ** 2 / (d * ls * ls)))
    K = k(X, X); I = torch.eye(n)[None]; f = torch.zeros(B, n)
    for _ in range(12):
        p = sig(f + mu); W = (p * (1 - p)).clamp_min(1e-6); s = W.sqrt(); L = torch.linalg.cholesky(I + s[:, :, None] * K * s[:, None]); b = W * f + y - p; a = b - s * torch.cholesky_solve((s * (K @ b[..., None])[..., 0])[..., None], L)[..., 0]; f = .5 * f + .5 * (K @ a[..., None])[..., 0] if _ < 3 else (K @ a[..., None])[..., 0]
    p = sig(f + mu); s = (p * (1 - p)).clamp_min(1e-6).sqrt(); L = torch.linalg.cholesky(I + s[:, :, None] * K * s[:, None]); ks = k(Xq, X); m = (ks @ (y - p)[..., None])[..., 0]; v = torch.linalg.solve_triangular(L, s[:, :, None] * ks.transpose(1, 2), upper=False)
    kd = (c0 ** 2 + amp ** 2 * (Xq ** 2).sum(-1) / d) if ls is None else torch.full(m.shape, c0 ** 2 + amp ** 2); var = (kd - (v ** 2).sum(1)).clamp_min(0); return sig((m + mu) / torch.sqrt(1 + np.pi * var / 8)).numpy()


def platt(l, y, lq, sa, sb):
    """l, y (B,n): stated log-odds and outcomes of the local attempts. Fits a*l+b with a pulled to 1 (sa) and b to 0 (sb)."""
    if sa == 0 and sb == 0: return 1 / (1 + np.exp(-lq))
    l, y, lq = np.clip(l, -8, 8), np.asarray(y, float), np.clip(lq, -8, 8); a, b = np.ones(len(l)), np.zeros(len(l)); pa, pb = 1 / max(sa, 1e-3) ** 2, 1 / max(sb, 1e-3) ** 2
    for _ in range(25):
        p = 1 / (1 + np.exp(-(a[:, None] * l + b[:, None]))); w = p * (1 - p); g0, g1 = ((p - y) * l).sum(1) + pa * (a - 1), (p - y).sum(1) + pb * b; h00, h01, h11 = (w * l * l).sum(1) + pa, (w * l).sum(1), w.sum(1) + pb; D = h00 * h11 - h01 ** 2; a, b = a - np.clip((h11 * g0 - h01 * g1) / D, -1, 1), b - np.clip((h00 * g1 - h01 * g0) / D, -1, 1)
    return 1 / (1 + np.exp(-(a[:, None] * lq + b[:, None])))


def rate(y, m, base, k): return np.repeat(((np.sum(y, 1) + k * base) / (y.shape[1] + k))[:, None], m, 1)


def plan_np(p): return np.stack([p[..., 0] * 20, p[..., 1] * 20, np.sin(2 * p[..., 2]), np.cos(2 * p[..., 2]), p[..., 3] * 25, np.log(p[..., 4]) - .9, p[..., 5] * 3 - 3.3, p[..., 4] / 2.5 - 1.2], -1)
def squash(tr, *xs, k=None):
    """Same scaling for every input: centre and scale with the other sites' recordings (no labels), then keep the k strongest directions."""
    m, s = tr.mean(0), tr.std(0) + 1e-6; T = (tr - m) / s
    if k and k < T.shape[1]: V = np.linalg.eigh(T.T @ T)[1][:, ::-1][:, :k]; sd = (T @ V).std(0) + 1e-6; return [(((x - m) / s) @ V) / sd for x in xs]
    return [(x - m) / s for x in xs]


def measure(scene, plan):
    """The same 21 exact measurements as gen.hand, for whole arrays. Used to measure again after the plan is corrected for a site's aim error."""
    k, S, h, pos, yaw = scene[..., 0].astype(int), scene[..., 1:4], scene[..., 4:7], scene[..., 7:9], scene[..., 9]; c, s = np.cos(yaw), np.sin(yaw); d = plan[..., :2] - pos; off, along = c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]; a = (plan[..., 2] - yaw + np.pi / 2) % np.pi - np.pi / 2
    hw = S[..., 0]; hl = np.where(k == 1, S[..., 0], S[..., 1]); wide = np.abs(np.cos(a)) * hw + np.abs(np.sin(a)) * hl; top = np.choose(k, [2 * S[..., 2], 2 * S[..., 2], 2 * S[..., 0], 2 * S[..., 2], 2 * np.maximum(S[..., 2], h[..., 2])]); bar, knob = S.prod(-1), h.prod(-1)
    com = np.where(k == 4, 2.2 * knob * (S[..., 1] + h[..., 1]) / np.maximum(bar + 2.2 * knob, 1e-12), 0); vol = np.choose(k, [8 * bar, 2 * np.pi * S[..., 0] ** 2 * S[..., 2], 2 * np.pi * S[..., 0] ** 2 * S[..., 1], 4 / 3 * np.pi * bar, 8 * (bar + knob)]) * 1e4
    return np.concatenate([np.stack([off, along, np.abs(along - com), np.abs(a), np.sin(a) ** 2, wide, .042 - wide - np.abs(off), top, plan[..., 3] / top, np.maximum(plan[..., 3] - .012, .002), plan[..., 4], plan[..., 5], vol, plan[..., 4] / vol, hw, hl], -1), np.eye(5)[k]], -1)
