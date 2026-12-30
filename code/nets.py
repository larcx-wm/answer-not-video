"""The world model (a small JEPA) and its direct rival.
World model: picture -> hidden code z: 64 numbers from an eye of its own and 64 from a frozen picture model (the smallest DINOv2; DINO-WM and V-JEPA 2-AC also forecast the codes of a frozen model). From the code before the grab and the planned move it forecasts the code after closing (z1) and at the end (z2). No pictures are drawn and no labels are used.
Memory: a reader turns past attempts at a site into one short code c that the forecast may use.
Direct rival: the same parts and sizes, but it forecasts the failure odds themselves."""
import torch, torch.nn as nn, torch.nn.functional as F
DZ, DC, DP = 64, 64, 8                                     # numbers from one eye, in the site memory, in the plan
DW = 2 * DZ                                               # numbers in the world model's code of a picture


def half(x):
    """Half precision while training (about twice as fast on this processor), the same for the world model and its rivals. Everything that is scored uses full precision."""
    return torch.autocast("cpu", torch.bfloat16, enabled=x.device.type == "cpu" and (torch.is_grad_enabled() or torch.is_autocast_enabled("cpu")))


def device():
    import os; return os.environ.get("DEV") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def plan_in(p): return torch.stack([p[..., 0] * 20, p[..., 1] * 20, torch.sin(2 * p[..., 2]), torch.cos(2 * p[..., 2]), p[..., 3] * 25, torch.log(p[..., 4]) - .9, p[..., 5] * 3 - 3.3, p[..., 4] / 2.5 - 1.2], -1)


class Eye(nn.Module):
    def __init__(s, dz=DZ, ch=(32, 64, 96, 128)):
        super().__init__(); c = lambda a, b, k=3: nn.Sequential(nn.Conv2d(a, b, k, 2, k // 2), nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1), nn.GroupNorm(8, b), nn.SiLU())
        s.f = nn.Sequential(nn.Conv2d(5, ch[0], 5, 2, 2), nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], ch[1], 3, 2, 1), nn.GroupNorm(8, ch[1]), nn.SiLU(), c(ch[1], ch[2]), c(ch[2], ch[3])); s.h = nn.Sequential(nn.Linear(ch[3] * 16, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Linear(512, dz)); g = torch.linspace(-1, 1, 64); s.register_buffer("g", torch.stack(torch.meshgrid(g, g, indexing="ij"))[None])
    def forward(s, u8):
        x = u8.permute(0, 3, 1, 2).float() / 127.5 - 1
        with half(x): y = s.f(torch.cat([x, s.g.expand(len(x), -1, -1, -1)], 1))
        with torch.autocast("cpu", enabled=False): return s.h(y.float().flatten(1))


class Trunk(nn.Module):
    """Residual network whose layers are steered by the plan and the memory."""
    def __init__(s, di, do, dc=DC, h=320, L=3): super().__init__(); s.i = nn.Linear(di, h); s.c = nn.Sequential(nn.Linear(dc + DP + di, h), nn.GELU(), nn.Linear(h, h)); s.n = nn.ModuleList([nn.LayerNorm(h, elementwise_affine=False) for _ in range(L)]); s.m = nn.ModuleList([nn.Linear(h, 3 * h) for _ in range(L)]); s.f = nn.ModuleList([nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Linear(2 * h, h)) for _ in range(L)]); s.o = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, do))
    def forward(s, z, p, c):
        with half(z):
            x = s.i(z); g = s.c(torch.cat([c, p, z], -1))
            for n, m, f in zip(s.n, s.m, s.f): sh, sc, ga = m(g).chunk(3, -1); x = x + ga * f(n(x) * (1 + sc) + sh)
            y = s.o(x)
        return y.float()


class Forecast(nn.Module):
    def __init__(s, dc=DC): super().__init__(); s.a = Trunk(DW, DW, dc); s.b = Trunk(DW, DW, dc)
    def forward(s, z, p, c): z1 = z + s.a(z, p, c); return z1, z1 + s.b(z1, p, c)


class Block(nn.Module):
    def __init__(s, d, h=4): super().__init__(); s.h = h; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d); s.n1 = nn.LayerNorm(d); s.n2 = nn.LayerNorm(d); s.f = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))
    def forward(s, q, x, m): B, T, D = q.shape; f = lambda y, n: y.view(B, n, s.h, D // s.h).transpose(1, 2); Q = s.qkv(s.n1(q)).chunk(3, -1)[0]; _, K, V = s.qkv(s.n1(x)).chunk(3, -1); y = F.scaled_dot_product_attention(f(Q, T), f(K, x.shape[1]), f(V, x.shape[1]), attn_mask=m[:, None, None]); q = q + s.o(y.transpose(1, 2).reshape(B, T, D)); return q + s.f(s.n2(q))


class Reader(nn.Module):
    """Past attempts -> one site code. Six query slots look at the attempts (no attempt looks at another, so 250 attempts stay cheap)."""
    def __init__(s, di, dc=DC, d=192, L=3): super().__init__(); s.i = nn.Sequential(nn.Linear(di, 2 * d), nn.GELU(), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d)); s.q = nn.Parameter(.02 * torch.randn(1, 6, d)); s.e = nn.Parameter(.02 * torch.randn(1, 1, d)); s.b = nn.ModuleList([Block(d) for _ in range(L)]); s.o = nn.Sequential(nn.LayerNorm(6 * d), nn.Linear(6 * d, dc))
    def forward(s, t, keep):
        with half(t): return s.go(t, keep)
    def go(s, t, keep):
        B = len(t); x = torch.cat([s.e.expand(B, 1, -1), s.i(t)], 1); m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=t.device), keep], 1); q = s.q.expand(B, -1, -1)
        for b in s.b: q = b(q, x, m)
        return s.o(q.flatten(1)).float()


class World(nn.Module):
    def __init__(s): super().__init__(); s.read = Reader(3 * DW + DP); s.f = Forecast()
class Direct(nn.Module):
    """Same reader and trunk. Its past attempts also carry the label. Works on codes of the picture before (and after, for past attempts).
    more > 0: the asked grab also comes with that many extra numbers. That is how the world model's forecast is handed to an otherwise identical network."""
    def __init__(s, dz=DZ, after=True, more=0, L=3): super().__init__(); s.after = after; s.read = Reader((3 if after else 1) * dz + DP + 1); s.f = Trunk(dz + more, 1, L=L)
    def forward(s, z0, p, Z, P, Y, keep, more=None):
        t = torch.cat([Z.flatten(2) if s.after else Z[:, :, 0], P, Y[..., None] * 2 - 1], -1); c = s.read(t, keep)
        return s.f(z0 if more is None else torch.cat([z0, more], -1), p, c[:, None].expand(-1, z0.shape[1], -1))[..., 0]


READERS = dict(ahead=2 * DW + DP, all=3 * DW + DP)            # a reader sees the forecast and the plan; "all" also the picture before the grab
def reader(d): return nn.Sequential(nn.Linear(d, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 1))


def sigreg(z, proj=256, knots=17, tmax=3.):
    """LeJEPA's test that the codes are spread out evenly, so the model can't cheat by making every code the same."""
    t = torch.linspace(0, tmax, knots, device=z.device); dt = tmax / (knots - 1); w = torch.full((knots,), 2 * dt, device=z.device); w[[0, -1]] = dt; phi = torch.exp(-t * t / 2); d = torch.randn(z.shape[1], proj, device=z.device); d = d / d.norm(dim=0)
    x = (z @ d).unsqueeze(-1) * t; e = (x.cos().mean(0) - phi) ** 2 + x.sin().mean(0) ** 2; return ((e @ (w * phi)) * len(z)).mean()
def adam(ps, lr, n): ps = list(ps); o = torch.optim.AdamW(ps, lr, weight_decay=1e-3, betas=(.9, .95)); return ps, o, torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=n, pct_start=.05, final_div_factor=100)
def step(l, ps, o, s): o.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.); o.step(); s.step()
