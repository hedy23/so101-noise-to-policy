"""Privileged scripted expert (state-feedback) for the gate-place task.

It uses true object/gate state, which the learned policy never sees. Every
call maps the *current* simulator state (+ its own phase memory) to the next
joint target, so it can also label states visited by the learner (DAgger).
"""
import mujoco
import numpy as np

from gate_env import ARM, PADS, GATE_HALF, TABLE_Z, CTRL_DT

OPEN, SQUEEZE = 62.0, 21.0
V_MAX = 0.20           # m/s TCP speed
GRASP_Z = 0.018
CROSS_Y = 0.062
RAIL_HALF = 0.062


def wrap_pi_half(a):
    """Jaw axis is symmetric under pi."""
    return (a + np.pi / 2) % np.pi - np.pi / 2


class IK:
    def __init__(self, model):
        self.m = model
        self.work = mujoco.MjData(model)
        self.idx = np.array([model.joint(j).qposadr[0] for j in ARM])
        self.lo = np.array([model.joint(j).range[0] for j in ARM])
        self.hi = np.array([model.joint(j).range[1] for j in ARM])
        self.sites = [model.site(s).id for s in PADS]
        self.home = np.radians([-25, -10, 10, 85, 0])

    def feat(self, q):
        w = self.work
        w.qpos[self.idx] = q
        mujoco.mj_kinematics(self.m, w)
        l, r = (w.site_xpos[s] for s in self.sites)
        mid = (l + r) / 2
        lon = w.site_xmat[self.sites[0]].reshape(3, 3)[:, 1]
        radial_angle = np.arctan2(mid[1], mid[0] - .0388353)
        radial = np.array([np.cos(radial_angle), np.sin(radial_angle), 0.])
        tilt = np.arctan2(lon @ radial, lon[2])
        jaw = l - r
        yaw = np.arctan2(jaw[1], jaw[0])
        return mid, tilt, yaw

    def solve(self, q0, xyz, yaw, tilt=0.0, iters=60, w_ori=0.06):
        wts = np.array([1, 1, 1, w_ori, w_ori])

        def resid(qq):
            mid, ti, ya = self.feat(qq)
            return wts * np.r_[xyz - mid, tilt - ti, wrap_pi_half(yaw - ya)]

        best = None
        for start in (q0, self.home):
            q = np.array(start, dtype=float)
            e = resid(q); cost = e @ e; lam = 1e-4
            for _ in range(iters):
                if np.linalg.norm(e[:3]) < 3e-4 and np.abs(e[3:]).max() < w_ori * np.radians(0.5):
                    break
                h = 1e-5
                J = np.column_stack([(e - resid(q + h * dq)) / h for dq in np.eye(5)])
                dq = np.linalg.solve(J.T @ J + lam * np.eye(5), J.T @ e)
                qn = np.clip(q + dq, self.lo, self.hi)
                en = resid(qn); cn = en @ en
                if cn < cost:
                    q, e, cost, lam = qn, en, cn, max(lam * 0.3, 1e-7)
                else:
                    lam *= 5
            if best is None or cost < best[2]:
                best = (q, e, cost)
            if np.linalg.norm(best[1][:3]) < 1e-3:
                break
        q, e, _ = best
        return q, np.linalg.norm(e[:3])


class Expert:
    PHASES = ["approach", "descend", "close", "lift", "to_tray", "wait", "lower", "release",
              "retreat", "done"]
    HOVER_Z = 0.115
    CLEAR_DX = GATE_HALF[0] + 0.040

    def __init__(self, env):
        self.env = env
        self.ik = IK(env.model)
        self.reset()

    def reset(self):
        self.phase = 0
        self.timer = 0
        self.q_cmd = None

    @staticmethod
    def tilt_for(z):
        return -0.72 * float(np.clip((z - 0.045) / 0.075, 0, 1))

    def shuttle_clear(self, horizon):
        env = self.env
        ts = env.t + np.linspace(0, horizon, 25)
        return bool(np.all(np.abs(env.gate_x(ts) - env.p["tray_xy"][0]) > self.CLEAR_DX))

    def act(self):
        env = self.env
        ph = self.PHASES[self.phase]
        tcp = env.tcp()
        can_pos, can_quat = env.can_pose()
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, can_quat)
        can_yaw = np.arctan2(R[3], R[0])
        p = env.p
        hz = self.HOVER_Z
        gap, yaw, nxt = OPEN, np.pi / 2, False
        place = np.r_[p["tray_xy"], GRASP_Z + 0.010]
        # keep the phase machine consistent with the true state (needed for DAgger labels)
        d_can = np.linalg.norm(tcp - can_pos)
        if ph in ("lift", "to_tray", "wait", "lower") and d_can <= 0.03 and env.gap_mm() > 40.0                 and can_pos[2] < 0.03:
            self.phase, self.timer, ph = 2, 0, "close"     # at the can but jaws still open: close first
        elif ph in ("lift", "to_tray", "wait", "lower") and d_can > 0.03 and not env.can_in_pads():
            self.phase, self.timer, ph = 0, 0, "approach"
        elif ph == "close" and d_can > 0.015:
            self.phase, self.timer, ph = 0, 0, "approach"
        elif ph == "descend" and np.linalg.norm(tcp[:2] - can_pos[:2]) > 0.02:
            self.phase, self.timer, ph = 0, 0, "approach"
        if ph == "approach":
            goal = np.r_[can_pos[:2], 0.09]; yaw = can_yaw
            nxt = np.linalg.norm(tcp - goal) < 0.008
        elif ph == "descend":
            goal = np.r_[can_pos[:2], GRASP_Z]; yaw = can_yaw
            nxt = np.linalg.norm(tcp - goal) < 0.004
        elif ph == "close":
            goal = np.r_[can_pos[:2], GRASP_Z]; yaw, gap = can_yaw, SQUEEZE
            self.timer += 1; nxt = self.timer >= 6
        elif ph == "lift":
            goal = np.r_[tcp[:2], hz]; gap = SQUEEZE
            nxt = tcp[2] > hz - 0.02
        elif ph == "to_tray":
            goal = np.r_[p["tray_xy"], hz]; gap = SQUEEZE
            nxt = np.linalg.norm(tcp - goal) < 0.008
        elif ph == "wait":
            goal = np.r_[p["tray_xy"], hz]; gap = SQUEEZE
            nxt = self.shuttle_clear(1.7)
        elif ph == "lower":
            goal = place; gap = SQUEEZE
            nxt = np.linalg.norm(tcp - goal) < 0.005
        elif ph == "release":
            goal = place; gap = OPEN
            self.timer += 1; nxt = self.timer >= 4
        else:  # retreat / done
            goal = np.r_[p["tray_xy"], hz]; gap = OPEN
            if env.gap_mm() < 45.0 and tcp[2] < 0.06:   # jaws still closed: open in place first
                goal = np.r_[tcp[:2], tcp[2]]
            nxt = ph == "retreat" and tcp[2] > hz - 0.015
        if nxt:
            self.phase = min(self.phase + 1, len(self.PHASES) - 1)
            self.timer = 0
        delta = goal - tcp
        step = V_MAX * CTRL_DT * 1.6
        n = np.linalg.norm(delta)
        target = tcp + (delta if n < step else delta / n * step)
        q0 = env.data.qpos[self.ik.idx] if self.q_cmd is None else self.q_cmd
        q, err = self.ik.solve(q0, target, yaw, tilt=self.tilt_for(target[2]))
        self.q_cmd = q
        return np.r_[q, gap]
