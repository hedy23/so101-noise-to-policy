"""Roll out episodes in parallel.

mode=expert : expert drives (optionally with DART action noise), expert labels.
mode=dagger : learner drives (with prob beta the expert does), expert labels every state.
mode=eval   : learner drives, no labels kept, report outcome.
"""
import argparse
import multiprocessing as mp
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def history(buf, t, hist):
    return np.stack([buf[max(t - h, 0)] for h in hist], 1)  # (3 cams, T, H, W, 3)


def worker(args):
    seeds, mode, policy_path, beta, noise, outdir = args
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)
    from gate_env import GateEnv, MAX_STEPS
    from expert import Expert
    from policy import RGBPolicy, HIST
    env = GateEnv()
    ex = Expert(env)
    pol = None
    if mode != "expert":
        pol = RGBPolicy()
        pol.load_state_dict(torch.load(policy_path, map_location="cpu"))
        pol.eval()
    results = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 99991)
        obs = env.reset(seed)
        ex.reset()
        frames, labels, tcp_log = [obs], [], []
        ep_noise = noise * rng.uniform(0, 1) if mode == "expert" else 0.0
        drift = np.zeros(6)
        hover = 0                          # steps spent holding the can above the tray (same rule as make_video.py)
        for k in range(MAX_STEPS):
            a_exp = ex.act()               # expert label for the current state
            labels.append(a_exp)
            if mode == "expert" or rng.uniform() < beta:
                drift = 0.8 * drift + rng.normal(0, ep_noise, 6) * np.r_[1, 1, 1, 1, 1, 0]
                a = a_exp + drift
            else:
                a = pol.act(history(frames, len(frames) - 1, HIST))[0]
            obs = env.step(a)
            frames.append(obs)
            tcp = env.tcp()
            if np.linalg.norm(tcp[:2] - env.p["tray_xy"]) < 0.015 and tcp[2] > 0.095 and env.can_pose()[0][2] > 0.06:
                hover += 1
            if env.collided:
                break
            if mode == "expert" and ex.PHASES[ex.phase] == "done":
                break
            if mode != "expert" and k > 20 and env.grade()[0] and env.tcp()[2] > 0.09:
                break
        ok, why = env.grade()
        results.append((seed, ok, why, k + 1, hover))
        if outdir is not None and mode != "eval":
            T = len(labels)
            np.savez(Path(outdir) / f"{mode}_{seed}.npz",
                     frames=np.stack(frames[:T]).astype(np.uint8),
                     actions=np.array(labels, np.float32), ok=ok)
    return results


def run(seeds, mode, policy_path=None, beta=0.0, noise=0.0, outdir=None, workers=6):
    if outdir:
        Path(outdir).mkdir(parents=True, exist_ok=True)
    chunks = [seeds[i::workers] for i in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        res = pool.map(worker, [(c, mode, policy_path, beta, noise, outdir) for c in chunks])
    return [r for part in res for r in part]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="expert")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--policy")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--csv", help="write one row per seed (seed, success, outcome, duration, hover-wait) to this file")
    a = ap.parse_args()
    t = time.time()
    res = run(list(range(a.start, a.start + a.n)), a.mode, a.policy, a.beta, a.noise, a.out, a.workers)
    c = Counter(r[2] for r in res)
    print(f"{a.mode}: success {sum(r[1] for r in res)}/{len(res)}  {dict(c)}  "
          f"mean steps {np.mean([r[3] for r in res]):.1f}  {time.time()-t:.0f}s", flush=True)
    if a.csv:
        Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.csv, "w", encoding="utf-8") as f:
            f.write("seed,success,outcome,duration_s,hover_wait_s\n")
            for seed, ok, why, steps, hover in sorted(res):
                f.write(f"{seed},{int(ok)},{why},{steps / 10:.1f},{hover / 10:.1f}\n")
