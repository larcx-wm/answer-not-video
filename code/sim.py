"""A simulated grab (MuJoCo): two fingers close on an object, lift it, swing it sideways and hold it.

Site   = things that stay the same at one place: pad friction, how heavy things are, how strong the grip is, how badly the
         robot is calibrated, how shaky it is, where the camera hangs, light, table colour, which objects turn up.
Scene  = what the camera can see before the move. Plan = the planned move. Both are known before the grab.
Hidden = what nobody can see and what differs every time: this object's weight and slipperiness, and the arm's small errors.
The true failure odds of a grab are found by keeping site, scene and plan and drawing the hidden part again and again."""
import numpy as np, mujoco

KINDS = ["box", "can", "roll", "egg", "tee"]
DT, T_DOWN, T_CLOSE, T_LIFT, T_SWING, T_HOLD = .0025, .16, .22, .30, .34, .10


PHYSICS, LOOKS = ("mu", "dens", "grip", "bias", "shake"), ("cam", "light", "table")
def new_site(r, out=()):
    """out names the settings that must lie outside the range seen in training, by up to half that range on either side."""
    def u(lo, hi, far=False): return (lo + hi) / 2 + (hi - lo) * (r.uniform(.5, 1) * r.choice([-1, 1]) if far else r.uniform(-.5, .5))
    f = {k: k in out for k in PHYSICS + LOOKS}
    return dict(mu=float(np.exp(u(np.log(.28), np.log(.85), f["mu"]))), dens=float(np.exp(u(np.log(250), np.log(1100), f["dens"]))), grip=float(np.exp(u(np.log(.7), np.log(1.4), f["grip"]))),
                bias=np.array([u(-.008, .008, f["bias"]), u(-.008, .008, f["bias"]), u(-.12, .12, f["bias"])]), shake=float(np.exp(u(np.log(.0015), np.log(.006), f["shake"]))),
                cam=np.array([u(-h, h, f["cam"]) for h in (.03, .03, .03, .05, .05, .05)]), light=u(.45, .95, f["light"]), table=np.clip(np.array([u(.15, .8, f["table"]) for _ in range(3)]), 0, 1), mix=r.dirichlet(np.full(5, 1.2)))


def new_scene(r, site):
    k = int(r.choice(5, p=site["mix"])); w = r.uniform
    if k == 0: s = [w(.012, .034), w(.015, .045), w(.015, .045)]                       # box: half width, half length, half height
    elif k == 1: s = [w(.014, .034), 0, w(.02, .05)]                                    # can, standing
    elif k == 2: s = [w(.012, .030), w(.02, .055), 0]                                   # roll, lying
    elif k == 3: s = [w(.014, .034), w(.018, .045), w(.014, .032)]                      # egg
    else: s = [w(.010, .018), w(.035, .060), w(.010, .018)]                             # tee: a bar with a heavy head on one end
    head = np.array([w(.018, .032), w(.012, .020), w(.012, .024)]) if k == 4 else np.zeros(3)
    return dict(kind=k, size=np.array(s, float), head=head, pos=np.array([w(-.04, .04), w(-.04, .04)]), yaw=float(w(-np.pi / 2, np.pi / 2)), rgb=np.array([w(.1, 1) for _ in range(3)]))


def new_plan(r, sc):
    """A plain planner that aims at the object with some error. x, y, turn of the hand, height of the finger tips, grip force, speed."""
    along = r.normal(0, .35) * max(sc["size"][1], .012); off = r.normal(0, .007); c, s = np.cos(sc["yaw"]), np.sin(sc["yaw"])
    xy = sc["pos"] + np.array([c * off - s * along, s * off + c * along]); turn = sc["yaw"] + r.normal(0, .22) + (np.pi / 2 if r.random() < .12 else 0)
    top = height(sc); z = r.uniform(.15, .95) * top
    return np.array([xy[0], xy[1], (turn + np.pi / 2) % np.pi - np.pi / 2, z, r.uniform(.8, 5), r.uniform(.6, 1.6)])


def new_hidden(r, site):
    e = r.normal(size=8)
    return dict(mu=site["mu"] * np.exp(.25 * e[0]), dens=site["dens"] * np.exp(.40 * e[1]), xy=site["bias"][:2] + site["shake"] * e[2:4], turn=site["bias"][2] + .06 * e[4], z=.002 * e[5], force=site["grip"] * np.exp(.10 * e[6]), com=.25 * e[7])


def height(sc): k, s = sc["kind"], sc["size"]; return 2 * (s[2] if k in (0, 1, 3) else s[0] if k == 2 else max(s[2], sc["head"][2]))
def rest_z(sc): return height(sc) / 2


def geoms(sc):
    """(type, size, position, turn) of the object's parts, in its own frame. The hand closes along x."""
    k, s, h = sc["kind"], sc["size"], sc["head"]
    if k == 0: return [("box", s, (0, 0, 0), "1 0 0 0")]
    if k == 1: return [("cylinder", (s[0], s[2]), (0, 0, 0), "1 0 0 0")]
    if k == 2: return [("cylinder", (s[0], s[1]), (0, 0, 0), "0.70710678 0.70710678 0 0")]
    if k == 3: return [("ellipsoid", s, (0, 0, 0), "1 0 0 0")]
    b = rest_z(sc); return [("box", s, (0, 0, s[2] - b), "1 0 0 0"), ("box", h, (0, s[1] + h[1], h[2] - b), "1 0 0 0")]


def xml(sc, hid):
    f = lambda v: " ".join("%.6g" % x for x in np.atleast_1d(v)); g = geoms(sc); body = ""
    for i, (t, s, p, q) in enumerate(g):
        d = hid["dens"] * (2.2 if i else 1.0)
        body += f'<geom type="{t}" size="{f(s)}" pos="{f(p)}" quat="{q}" density="{d:.5g}" friction="{hid["mu"]:.5g} .004 .0002" condim="4"/>'
    y = max(sc["size"][1], .01) * hid["com"]                                              # nobody can see that the weight sits off the middle
    body += f'<geom type="sphere" size=".004" pos="0 {y:.5g} 0" mass="{.25 * hid["dens"] * vol(sc):.6g}" contype="0" conaffinity="0"/>'
    return f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="8" iterations="12" ls_iterations="8"/>
<default><position kp="4000" dampratio="1"/></default><worldbody>
<geom name="table" type="plane" size="1 1 .1" friction=".5 .004 .0002" condim="4"/>
<body name="hand" pos="0 0 0" gravcomp="1"><inertial pos="0 0 .1" mass="1.5" diaginertia=".004 .004 .004"/>
<joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/><joint name="z" type="slide" axis="0 0 1"/><joint name="t" type="hinge" axis="0 0 1" damping=".05"/>
<geom type="box" size=".055 .014 .012" pos="0 0 .082" contype="0" conaffinity="0"/>
<body name="fl" pos="0 0 0" gravcomp="1"><joint name="l" type="slide" axis="-1 0 0" range="-.0 .045" limited="true" damping="4"/><geom type="box" size=".005 .010 .035" pos="-.005 0 .035" mass=".06" friction="{hid["mu"]:.5g} .004 .0002" condim="4"/></body>
<body name="fr" pos="0 0 0" gravcomp="1"><joint name="r" type="slide" axis="1 0 0" range="-.0 .045" limited="true" damping="4"/><geom type="box" size=".005 .010 .035" pos=".005 0 .035" mass=".06" friction="{hid["mu"]:.5g} .004 .0002" condim="4"/></body></body>
<body name="obj" pos="0 0 0"><freejoint/>{body}</body></worldbody>
<equality><joint joint1="l" joint2="r" solref=".004 1"/></equality>
<contact><exclude body1="fl" body2="fr"/><exclude body1="hand" body2="fl"/><exclude body1="hand" body2="fr"/></contact>
<actuator><position joint="x"/><position joint="y"/><position joint="z" kp="6000"/><position joint="t" kp="60"/><motor joint="l"/><motor joint="r"/></actuator></mujoco>'''


def vol(sc):
    v = 0
    for t, s, _, _ in geoms(sc): v += 8 * s[0] * s[1] * s[2] if t == "box" else 2 * np.pi * s[0] ** 2 * s[1] if t == "cylinder" else 4 / 3 * np.pi * s[0] * s[1] * s[2]
    return v


HOVER, UP, SIDE = .16, .10, .06
def smooth(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def grab(sc, plan, hid):
    """Runs one grab. Returns the poses (hand 4 + opening + object 7) before, after closing and at the end, plus what happened."""
    m = mujoco.MjModel.from_xml_string(xml(sc, hid)); d = mujoco.MjData(m)
    x, y = plan[:2] + hid["xy"]; t = plan[2] + hid["turn"]; z = max(plan[3] * .0 + tip(sc, plan) + hid["z"], .001); F = plan[4] * hid["force"]; sp = plan[5]
    d.qpos[:6] = [x, y, z + .05, t, .042, .042]; q0 = np.array([np.cos(sc["yaw"] / 2), 0, 0, np.sin(sc["yaw"] / 2)]); d.qpos[6:13] = [*sc["pos"], rest_z(sc) + .0005, *q0]
    d.ctrl[:] = [x, y, z + .05, t, 3, 3]; snap = lambda: np.r_[d.qpos[:4], d.qpos[4] + d.qpos[5], d.qpos[6:13]].copy()
    before = np.r_[0, 0, HOVER, 0, .084, *sc["pos"], rest_z(sc), *q0]; n = lambda s: int(round(s / DT)); lift, swing = T_LIFT / sp, T_SWING / sp
    for i in range(n(T_DOWN)): d.ctrl[2] = z + .05 * (1 - smooth((i + 1) / n(T_DOWN) * 1.15)); mujoco.mj_step(m, d)
    d.ctrl[4:6] = -F
    mujoco.mj_step(m, d, n(T_CLOSE)); mid = snap()
    for i in range(n(lift)): d.ctrl[2] = z + UP * smooth((i + 1) / n(lift)); mujoco.mj_step(m, d)
    for i in range(n(swing)): d.ctrl[0] = x + SIDE * smooth((i + 1) / n(swing)); mujoco.mj_step(m, d)
    mujoco.mj_step(m, d, n(T_HOLD)); end = snap(); up = d.xmat[m.body("obj").id].reshape(3, 3)[2, 2]
    held = end[7] > UP * .55 and abs(end[0] - end[5]) < .10; bad = bool(d.warning.number.sum()) or not np.isfinite(end).all()
    return before, mid, end, bool(held), float(np.degrees(np.arccos(np.clip(up, -1, 1)))), bad


def tip(sc, plan): return max(plan[3] - .012, .002)                                       # finger tips reach a bit below the planned height


def odds(sc, plan, site, r, n=40):
    """True odds of failure and of a bad tilt, by drawing the hidden part n times."""
    k = t = 0
    for _ in range(n): *_, h, a, _b = grab(sc, plan, new_hidden(r, site)); k += not h; t += (not h) or a > 20
    return k / n, t / n
