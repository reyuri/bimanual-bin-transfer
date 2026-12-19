"""Original reduced MuJoCo fixture. Two Cartesian hands, one constrained payload."""
import copy
import mujoco as mj
import numpy as np

from .route1 import grasp_targets, solve_ik

GOAL = .46
DT = .04
START_Z = .065


def model(mass=5., rim=.125):
    # Coordinate order: left X/Z, right X/Z, payload X/Z.
    hands, servos, links = [], [], []
    for side, y in (("left", .12), ("right", -.12)):
        hands.append(f"""
        <body name="{side}" pos="0 {y} {START_Z}">
          <joint name="{side}x" axis="1 0 0"/>
          <joint name="{side}z" axis="0 0 1"/>
          <geom type="sphere" size=".02" mass=".6" contype="0" conaffinity="0"/>
          <site name="{side}" size=".01"/>
        </body>""")
        links.append(f'<connect body1="{side}" body2="bin" anchor="0 0 0" solref=".004 1"/>')
        for axis in "xz":
            servos.append(f'<position joint="{side}{axis}" kp="4200" kv="190"/>')
    return mj.MjModel.from_xml_string(f"""
    <mujoco>
      <option timestep=".002" integrator="implicitfast"/>
      <default><joint type="slide" damping="1"/></default>
      <worldbody>
        <geom name="table" type="plane" size="1 1 .01"/>
        <geom name="rim" type="box" pos=".23 0 {rim/2}" size=".017 .25 {rim/2}"/>
        {''.join(hands)}
        <body name="bin" pos="0 0 {START_Z}">
          <joint axis="1 0 0"/><joint axis="0 0 1"/>
          <geom name="load" type="box" size=".065 .12 .045" mass="{mass}"/>
        </body>
      </worldbody>
      <equality>{''.join(links)}</equality>
      <actuator>{''.join(servos)}</actuator>
    </mujoco>""")


class Scene:
    def __init__(self, mass=5., rim=.125):
        self.model = model(mass, rim)
        self.data = mj.MjData(self.model)
        self.rim = rim
        self.collision = False
        mj.mj_forward(self.model, self.data)

    def fork(self):
        other = copy.copy(self)
        other.data = copy.copy(self.data)
        return other

    @property
    def xz(self):
        return self.data.body("bin").xpos[[0, 2]]

    def ik(self, x, z):
        m, d = self.model, copy.copy(self.data)

        def fk_jac(q):
            d.qpos[:4] = q
            mj.mj_forward(m, d)
            j = np.zeros((2, 3, m.nv))
            for k, name in enumerate(("left", "right")):
                mj.mj_jacSite(m, d, j[k], None, m.site(name).id)
            return d.site_xpos.copy(), j[:, :, :4]

        return solve_ik(fk_jac, d.qpos[:4], grasp_targets(np.eye(3), [x, 0., z], .12),
                        [-.05, -.05]*2, [.55, .30]*2)

    def step(self, command):
        self.data.ctrl[:] = command
        rim_id = self.model.geom("rim").id
        for _ in range(round(DT / self.model.opt.timestep)):
            mj.mj_step(self.model, self.data)
            if any(rim_id in (c.geom1, c.geom2) for c in self.data.contact):
                self.collision = True
        mj.mj_forward(self.model, self.data)

    def settled(self):
        x, z = self.xz
        return (not self.collision and abs(x-GOAL) < .008 and abs(z-.045) < .002
                and np.linalg.norm(self.data.qvel) < .003)


def ramp(start, end, steps):
    u = np.arange(1, steps+1)[:, None] / steps
    return start + (end - start) * (10*u**3 - 15*u**4 + 6*u**5)
