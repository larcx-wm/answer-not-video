"""Pictures of a grab, 64 x 64, from the site's own camera. One drawing model is reused; its shapes, colours, camera and light are set for every picture."""
import numpy as np, mujoco, sim
PX = 64
XML = f'''<mujoco><visual><headlight ambient=".25 .25 .25" diffuse="0 0 0" specular="0 0 0"/><global offwidth="{PX}" offheight="{PX}"/><quality shadowsize="1024"/></visual><worldbody>
<light name="sun" pos=".3 -.3 1" dir="-.3 .3 -1" directional="true" castshadow="true" diffuse=".8 .8 .8" specular=".1 .1 .1"/>
<camera name="cam" pos="0 -.36 .30" fovy="46"/><geom name="table" type="plane" size="1 1 .1"/>
<body name="hand"><joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><joint type="hinge" axis="0 0 1"/>
<geom type="box" size=".055 .014 .012" pos="0 0 .082" rgba=".25 .25 .28 1"/>
<body><joint type="slide" axis="-1 0 0"/><geom type="box" size=".005 .010 .035" pos="-.005 0 .035" rgba=".85 .85 .85 1"/></body><body><joint type="slide" axis="1 0 0"/><geom type="box" size=".005 .010 .035" pos=".005 0 .035" rgba=".85 .85 .85 1"/></body></body>
<body name="obj"><freejoint/><geom name="o0" type="box" size=".02 .02 .02"/><geom name="o1" type="box" size=".02 .02 .02"/></body></worldbody></mujoco>'''
TYPE = dict(box=mujoco.mjtGeom.mjGEOM_BOX, cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER, ellipsoid=mujoco.mjtGeom.mjGEOM_ELLIPSOID)


class Film:
    def __init__(s): s.m = mujoco.MjModel.from_xml_string(XML); s.d = mujoco.MjData(s.m); s.r = mujoco.Renderer(s.m, PX, PX); s.o = [mujoco.mj_name2id(s.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("o0", "o1")]
    def set(s, site, sc):
        m, c = s.m, site["cam"]; look = np.array([.012, 0, .062]) + c[3:] * .3; pos = np.array([0, -.36, .30]) + c[:3]; f = look - pos; f /= np.linalg.norm(f); rt = np.cross(f, [0, 0, 1]); rt /= np.linalg.norm(rt); up = np.cross(rt, f)
        q = np.empty(4); mujoco.mju_mat2Quat(q, np.stack([rt, up, -f], 1).ravel()); m.cam_pos[0] = pos; m.cam_quat[0] = q; m.light_diffuse[0] = site["light"]; m.geom_rgba[0] = [*site["table"], 1]; g = sim.geoms(sc)
        for i, k in enumerate(s.o):
            if i < len(g):
                t, z, p, qq = g[i]; z = list(z) + [0] * (3 - len(z)); m.geom_type[k] = TYPE[t]; m.geom_size[k] = z; m.geom_pos[k] = p; m.geom_quat[k] = [float(v) for v in qq.split()]; m.geom_rgba[k] = [*(sc["rgb"] * (1 if i == 0 else .75)), 1]; m.geom_rbound[k] = np.linalg.norm(z)
            else: m.geom_rgba[k] = 0; m.geom_size[k] = .0001
    def __call__(s, pose): p = pose; s.d.qpos[:] = [*p[:4], p[4] / 2, p[4] / 2, *p[5:]]; mujoco.mj_forward(s.m, s.d); s.r.update_scene(s.d, camera="cam"); return s.r.render()
