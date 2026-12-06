"""Obstacle-avoiding place task for SO-ARM101 + R4 parallel gripper (MuJoCo).

Scene: a canister on the +y side, a tray on the -y side, a static wall on y=0
and a moving gate pillar sliding along the wall top. The arm must pick the
canister, lift it over the wall, wait for the pillar to clear, cross, and place
it upright inside the tray. The policy observes only three RGB cameras:
rgb_scene_left, rgb_scene_right, wrist_rgb.
"""
import re
from pathlib import Path

import mujoco
import numpy as np

import os
REPO_ENV = Path(os.environ.get("SO101_REPO_ENV", Path(__file__).resolve().parents[1] / "repo" / "so101-sensing-cost" / "environment"))
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
PADS = ("left_sensor_frame", "right_sensor_frame")
CAMS = ("rgb_scene_left", "rgb_scene_right", "wrist_rgb")
IMG_H, IMG_W = 56, 96
CTRL_DT = 0.1          # policy / expert rate 10 Hz
TABLE_Z = -0.00763
MAX_STEPS = 260        # 26 s

HOME = np.array([-0.5488, -0.9613, 0.455, 1.6269, -0.4546])
GATE_HALF = np.array([0.035, 0.014, 0.011])
GATE_Z = 0.055            # shuttle centre height (world z)
WALL_X = (0.11, 0.34)


def _robot_xml():
    text = (REPO_ENV / "so101.xml").read_text(encoding="utf-8")
    meshdir = (REPO_ENV / "meshes").as_posix()
    text = text.replace('meshdir="meshes"', f'meshdir="{meshdir}"')
    # The R4 rack/rail/pinion visual CAD is not redistributed. Replace the six
    # visual-only meshes with simple boxes; contact pads (skins) stay exact.
    for name in ("left_rack", "right_rack", "rail", "support", "servo_plate", "pinion"):
        text = re.sub(rf'\s*<mesh name="{name}" file="[^"]+" />', "", text)
    text = re.sub(r'<geom name="left_rack"[^>]*/>',
                  '<geom name="left_rack" type="box" pos="-0.050 -0.040 0" size=".010 .030 .012" '
                  'material="jaw_shell" group="2" contype="0" conaffinity="0" mass="0" />', text)
    text = re.sub(r'<geom name="right_rack"[^>]*/>',
                  '<geom name="right_rack" type="box" pos="0.050 -0.040 0" size=".010 .030 .012" '
                  'material="jaw_shell" group="2" contype="0" conaffinity="0" mass="0" />', text)
    text = re.sub(r'<geom name="rail" [^>]*/>',
                  '<geom name="rail" type="box" pos="0 -.004 0" size=".062 .006 .016" material="graphite" '
                  'group="2" contype="0" conaffinity="0" mass="0" />', text)
    for name in ("support", "servo_plate", "pinion"):
        text = re.sub(rf'<geom name="{name}"[^>]*/>', "", text)
    # strip wrapper so it can be embedded
    text = re.sub(r"<mujoco[^>]*>", "", text, count=1).replace("</mujoco>", "")
    return text


SCENE_TAIL = """
  <worldbody>
    <body name="tray" pos=".21 -.08 -.00763">
      <geom name="tray_base" type="box" pos="0 0 .002" size=".040 .033 .002" rgba=".20 .45 .80 1" contype="1" conaffinity="14" />
      <geom name="tray_w" type="box" pos="-.039 0 .0065" size=".001 .033 .0045" rgba=".20 .45 .80 1" contype="1" conaffinity="14" />
      <geom name="tray_e" type="box" pos=".039 0 .0065" size=".001 .033 .0045" rgba=".20 .45 .80 1" contype="1" conaffinity="14" />
      <geom name="tray_n" type="box" pos="0 .032 .0065" size=".040 .001 .0045" rgba=".20 .45 .80 1" contype="1" conaffinity="14" />
      <geom name="tray_s" type="box" pos="0 -.032 .0065" size=".040 .001 .0045" rgba=".20 .45 .80 1" contype="1" conaffinity="14" />
    </body>
    <body name="wall" pos=".225 0 0">
      <geom name="wall" type="box" pos="0 0 0" size=".115 .006 .03" rgba=".85 .82 .70 1" contype="1" conaffinity="14" />
    </body>
    <body name="gate" mocap="true" pos=".30 -.08 .06">
      <geom name="gate" type="box" size="%g %g %g" rgba=".90 .18 .10 1" contype="1" conaffinity="14" />
    </body>
    <body name="can" pos=".2 .07 .01437">
      <freejoint name="can_free" />
      <geom name="can" type="box" size=".015 .013 .022" rgba=".95 .78 .12 1" mass=".032" contype="2" conaffinity="15" friction=".9 .003 .0002" />
      <geom name="can_lid" type="box" pos="0 0 .0216" size=".0151 .0131 .0006" rgba=".15 .55 .25 1" group="2" contype="0" conaffinity="0" mass="0" />
    </body>
  </worldbody>
""" % tuple(GATE_HALF)


def build_model():
    xml = f'<mujoco model="so101 gate place">{_robot_xml()}{SCENE_TAIL}</mujoco>'
    return mujoco.MjModel.from_xml_string(xml)


class GateEnv:
    def __init__(self, render=True):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm_q = np.array([m.joint(j).qposadr[0] for j in ARM])
        self.jaw_q = np.array([m.joint(j).qposadr[0] for j in ("jaw_left", "jaw_right")])
        self.act = np.array([m.actuator(n).id for n in ARM + ("jaw_left", "jaw_right")])
        self.can_q = m.joint("can_free").qposadr[0]
        self.can_body = m.body("can").id
        self.gate_mocap = m.body_mocapid[m.body("gate").id]
        self.n_sub = int(round(CTRL_DT / m.opt.timestep))
        m.vis.quality.shadowsize = 0
        m.vis.quality.offsamples = 0
        self.renderer = mujoco.Renderer(m, IMG_H, IMG_W) if render else None
        # geoms checked against obstacles: every robot geom below the base and the can
        robot_root = m.body("shoulder").id
        def under(b):
            while b != 0:
                if b == robot_root:
                    return True
                b = m.body_parentid[b]
            return False
        self.robot_geoms = [g for g in range(m.ngeom) if under(m.geom_bodyid[g])
                            and m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_MESH, mujoco.mjtGeom.mjGEOM_BOX)
                            and m.geom_size[g].max() > 0.004]
        self.can_geom = m.geom("can").id
        self.wall_geom = m.geom("wall").id
        self.gate_geom = m.geom("gate").id
        self.pad_geoms = {m.geom("left_skin").id, m.geom("right_skin").id}
        self.tray_base = m.geom("tray_base").id

    # ---------------- scene ----------------
    def reset(self, seed):
        rng = np.random.default_rng(seed)
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        p = {}
        p["wall_h"] = rng.uniform(0.035, 0.060)            # wall top height above table
        p["can_xy"] = np.array([rng.uniform(0.17, 0.25), rng.uniform(0.060, 0.090)])
        p["can_yaw"] = rng.uniform(-0.35, 0.35)
        p["tray_xy"] = np.array([rng.uniform(0.175, 0.245), rng.uniform(-0.095, -0.075)])
        p["gate_center"] = p["tray_xy"][0] + rng.uniform(-0.008, 0.008)
        p["gate_amp"] = rng.uniform(0.11, 0.13) * rng.choice([-1, 1])   # side it retreats to
        p["gate_travel"] = rng.uniform(0.8, 1.2)     # s per sweep
        p["gate_block"] = rng.uniform(1.5, 2.6)      # s parked over the tray
        p["gate_dwell"] = rng.uniform(2.0, 2.6)      # s parked away (the window)
        p["gate_period"] = p["gate_block"] + p["gate_dwell"] + 2 * p["gate_travel"]
        p["gate_phase"] = rng.uniform(0, p["gate_period"])
        self.p = p
        wh = p["wall_h"]
        m.geom_size[self.wall_geom][2] = wh / 2
        m.body_pos[m.body("wall").id] = [0.225, 0.0, TABLE_Z + wh / 2]
        m.body_pos[m.body("tray").id] = [p["tray_xy"][0], p["tray_xy"][1], TABLE_Z]
        # visual nuisance: light/colour jitter for robustness
        m.geom_rgba[self.wall_geom][:3] = np.clip(np.array([.85, .82, .70]) + rng.normal(0, .04, 3), 0, 1)
        m.light_diffuse[0] = np.clip(0.7 + rng.normal(0, .08), .4, 1.0)
        yaw = p["can_yaw"]
        d.qpos[self.can_q:self.can_q + 7] = [*p["can_xy"], 0.01437, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        home = HOME + rng.normal(0, 0.03, 5)
        d.qpos[self.arm_q] = home
        d.qpos[self.jaw_q] = gap_to_slide(60.0)
        d.ctrl[self.act] = np.r_[home, gap_to_slide(60.0), gap_to_slide(60.0)]
        self.t = 0.0
        self._place_gate()
        mujoco.mj_forward(m, d)
        self.collided = None
        self.steps = 0
        self.prev_frames = None
        return self.observe()

    def gate_x(self, t):
        p = self.p
        tau, dw, bl = p["gate_travel"], p["gate_dwell"], p["gate_block"]
        u = np.mod(np.asarray(t) + p["gate_phase"], p["gate_period"])
        # parked over tray (0) -> sweep out -> parked away (1) -> sweep back (cosine-eased)
        s = np.where(u < bl, 0.0,
            np.where(u < bl + tau, 0.5 - 0.5 * np.cos(np.pi * (u - bl) / tau),
            np.where(u < bl + tau + dw, 1.0, 0.5 + 0.5 * np.cos(np.pi * (u - bl - tau - dw) / tau))))
        return p["gate_center"] + p["gate_amp"] * s

    def _place_gate(self):
        self.data.mocap_pos[self.gate_mocap] = [self.gate_x(self.t), self.p["tray_xy"][1], GATE_Z]

    # ---------------- stepping ----------------
    def step(self, action):
        """action: 5 arm joint targets (rad) + gap (mm)."""
        a = np.asarray(action, dtype=float)
        lo = self.model.actuator_ctrlrange[self.act[:5], 0]
        hi = self.model.actuator_ctrlrange[self.act[:5], 1]
        self.data.ctrl[self.act[:5]] = np.clip(a[:5], lo, hi)
        s = gap_to_slide(float(np.clip(a[5], 10.5, 82.0)))
        self.data.ctrl[self.act[5:]] = [s, s]
        for k in range(self.n_sub):
            self.t += self.model.opt.timestep
            self._place_gate()
            mujoco.mj_step(self.model, self.data)
            if k % 5 == 4 and self.collided is None:
                self.collided = self._check_collision()
        self.steps += 1
        return self.observe()

    def _check_collision(self):
        m, d = self.model, self.data
        fromto = np.zeros(6)
        for obst, margin in ((self.gate_geom, 0.0), (self.wall_geom, 0.0)):
            for g in self.robot_geoms:
                if g in self.pad_geoms and obst == self.wall_geom:
                    pass
                dist = mujoco.mj_geomDistance(m, d, obst, g, 0.01, fromto)
                if dist < margin:
                    self.hit_geom = m.geom(g).name
                    return f"robot_hits_{'gate' if obst == self.gate_geom else 'wall'}"
            dist = mujoco.mj_geomDistance(m, d, obst, self.can_geom, 0.01, fromto)
            if dist < 0.0:
                return f"can_hits_{'gate' if obst == self.gate_geom else 'wall'}"
        return None

    # ---------------- observation ----------------
    def render(self):
        frames = []
        for cam in CAMS:
            self.renderer.update_scene(self.data, camera=cam)
            frames.append(self.renderer.render().copy())
        return np.stack(frames)  # (3, H, W, 3) uint8

    def observe(self):
        return self.render() if self.renderer is not None else None

    # ---------------- privileged state ----------------
    def tcp(self):
        l, r = (self.data.site(n) for n in PADS)
        return (l.xpos + r.xpos) / 2

    def jaw_axis(self):
        l, r = (self.data.site(n) for n in PADS)
        v = l.xpos - r.xpos
        return v / (np.linalg.norm(v) + 1e-9)

    def can_pose(self):
        q = self.data.qpos[self.can_q:self.can_q + 7]
        return q[:3].copy(), q[3:].copy()

    def gap_mm(self):
        return 82.414 - 2000 * self.data.qpos[self.jaw_q].mean()

    def joint_targets(self):
        return np.r_[self.data.ctrl[self.act[:5]], 82.414 - 2000 * self.data.ctrl[self.act[5]]]

    def can_in_pads(self):
        for c in self.data.contact[:self.data.ncon]:
            if self.can_geom in (c.geom1, c.geom2) and ({c.geom1, c.geom2} & self.pad_geoms):
                return True
        return False

    def grade(self):
        """Terminal success: can inside tray, upright, resting, released, no collision."""
        if self.collided:
            return False, self.collided
        pos, quat = self.can_pose()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, quat)
        up = R.reshape(3, 3)[2, 2]
        tray = self.data.geom_xpos[self.tray_base]
        rel = pos[:2] - tray[:2]
        if np.any(np.abs(rel) > np.array([0.038 - 0.010, 0.031 - 0.010])):
            return False, "outside_tray"
        if up < np.cos(np.radians(12)):
            return False, "tilted"
        if pos[2] > 0.03:
            return False, "not_resting"
        if self.can_in_pads():
            return False, "still_held"
        return True, "success"


def gap_to_slide(gap_mm):
    return (82.414 - gap_mm) * 0.0005
