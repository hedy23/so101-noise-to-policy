"""Behaviour cloning / DAgger aggregation training for the RGB-only policy."""
import argparse
import glob
import time

import numpy as np
import torch
import torch.nn.functional as F

from policy import RGBPolicy, HIST, K


def load(dirs):
    frames, acts, idx = [], [], []
    off = 0
    for d in dirs:
        for f in sorted(glob.glob(f"{d}/*.npz")):
            z = np.load(f)
            fr, ac = z["frames"], z["actions"]
            T = len(ac)
            frames.append(fr)
            acts.append(ac)
            for t in range(T):
                hist = [off + max(t - h, 0) for h in HIST]
                fut = [off + min(t + j, T - 1) for j in range(K)]
                idx.append(hist + fut)
            off += T
    return np.concatenate(frames), np.concatenate(acts), np.array(idx)


def augment(x, pad=4):
    """Random shift per camera (same shift across the history of a camera)."""
    b, c, t, h, w, ch = x.shape
    xp = F.pad(x.permute(0, 1, 2, 5, 3, 4).reshape(b * c, t * ch, h, w).float(), (pad,) * 4, mode="replicate")
    dx = torch.randint(0, 2 * pad + 1, (b * c,))
    dy = torch.randint(0, 2 * pad + 1, (b * c,))
    out = torch.stack([xp[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w] for i in range(b * c)])
    out = out.view(b, c, t, ch, h, w).permute(0, 1, 2, 4, 5, 3)
    # brightness / contrast jitter per camera
    g = 1 + 0.15 * (torch.rand(b, c, 1, 1, 1, 1) - 0.5)
    o = 20 * (torch.rand(b, c, 1, 1, 1, 1) - 0.5)
    return (out * g + o).clamp(0, 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    frames, acts, idx = load(a.data)
    print(f"samples {len(idx)}  frames {frames.shape} {frames.nbytes/1e9:.2f} GB", flush=True)
    frames_t = torch.from_numpy(frames)
    acts_t = torch.from_numpy(acts)
    pol = RGBPolicy()
    if a.init:
        pol.load_state_dict(torch.load(a.init))
    pol.a_mean[:] = acts_t.mean(0)
    pol.a_std[:] = acts_t.std(0) + 1e-3
    acts_n = (acts_t - pol.a_mean) / pol.a_std
    w = torch.tensor([1, 1, 1, 1, 1, 0.5])
    opt = torch.optim.AdamW(pol.parameters(), lr=a.lr, weight_decay=1e-4)
    n = len(idx)
    steps = a.epochs * (n // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    nh = len(HIST)
    perm_val = np.random.default_rng(0).permutation(n)
    val, tr = perm_val[: n // 20], perm_val[n // 20:]
    for ep in range(a.epochs):
        pol.train()
        t0 = time.time()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            b = idx[perm[i:i + a.bs]]
            x = frames_t[torch.from_numpy(b[:, :nh])]          # (B, T, 3, H, W, 3)
            x = augment(x.permute(0, 2, 1, 3, 4, 5))
            y = acts_n[torch.from_numpy(b[:, nh:])]             # (B, K, 6)
            pred = pol(x)
            loss = (F.smooth_l1_loss(pred, y, reduction="none", beta=0.1) * w).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        pol.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(val), 256):
                b = idx[val[i:i + 256]]
                x = frames_t[torch.from_numpy(b[:, :nh])].permute(0, 2, 1, 3, 4, 5)
                y = acts_n[torch.from_numpy(b[:, nh:])]
                vl += (F.l1_loss(pol(x), y, reduction="none") * pol.a_std).mean((0, 1)).sum().item() * len(b)
        print(f"ep {ep} train {tot/len(tr):.4f}  val L1(phys,sum) {vl/len(val):.4f}  {time.time()-t0:.0f}s", flush=True)
        torch.save(pol.state_dict(), a.out)


if __name__ == "__main__":
    main()
