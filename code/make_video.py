"""Record rollouts of the learned RGB-only policy as GIFs.

Top: an overview camera (for humans only). Bottom: the three 96x56 RGB inputs
the policy actually receives.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

from gate_env import GateEnv, MAX_STEPS
from policy import RGBPolicy, HIST
from collect import history


def main(weights, out_dir, seeds):
    torch.set_num_threads(4)
    pol = RGBPolicy()
    pol.load_state_dict(torch.load(weights, map_location="cpu"))
    pol.eval()
    env = GateEnv()
    big = mujoco.Renderer(env.model, 270, 480)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.19, -0.01, 0.04]
    cam.distance, cam.azimuth, cam.elevation = 0.55, 155, -32
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        obs = env.reset(seed)
        fr, gif = [obs], []
        hover = 0
        for k in range(MAX_STEPS):
            a = pol.act(history(fr, len(fr) - 1, HIST))[0]
            obs = env.step(a)
            fr.append(obs)
            tcp = env.tcp()
            if np.linalg.norm(tcp[:2] - env.p["tray_xy"]) < 0.015 and tcp[2] > 0.095 and env.can_pose()[0][2] > 0.06:
                hover += 1
            blocked = abs(env.gate_x(env.t) - env.p["tray_xy"][0]) < 0.075
            big.update_scene(env.data, camera=cam)
            top = big.render()
            inputs = np.concatenate([np.array(Image.fromarray(o).resize((160, 93), Image.NEAREST)) for o in obs], 1)
            canvas = np.zeros((270 + 93, 480, 3), np.uint8)
            canvas[:270] = top
            canvas[270:, :480] = inputs[:, :480]
            im = Image.fromarray(canvas)
            dr = ImageDraw.Draw(im)
            dr.text((6, 4), f"seed {seed}  t={env.t:4.1f}s  (policy input: 3 RGB only)", fill=(255, 255, 255))
            dr.text((6, 18), "shuttle over tray" if blocked else "tray clear", fill=(255, 120, 90) if blocked else (140, 230, 140))
            dr.text((6, 254), "overview (not seen by policy)", fill=(220, 220, 220))
            dr.text((6, 272), "policy inputs: left / right / wrist RGB", fill=(255, 255, 255))
            gif.append(im)
            if env.collided or (k > 20 and env.grade()[0] and env.tcp()[2] > 0.09):
                break
        ok, why = env.grade()
        for _ in range(8):
            gif.append(gif[-1])
        name = f"rollout_seed{seed}_{why}_wait{hover/10:.1f}s.gif"
        gif[0].save(out_dir / name, save_all=True, append_images=gif[1:], duration=100, loop=0)
        print(seed, ok, why, f"hover-wait {hover/10:.1f}s", len(gif), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
