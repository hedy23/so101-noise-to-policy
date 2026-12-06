"""RGB-only visuomotor policy: 3 cameras x 3-frame history -> chunk of joint targets.

Inputs  : uint8 frames (B, 3 cams, 3 times, H, W, 3) — times = (t, t-2, t-6) control steps
Outputs : (B, K, 6) normalised [5 arm joint targets (rad), gripper gap (mm)]
No proprioception, no privileged state.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

HIST = (0, 2, 6)
K = 4


class SpatialSoftmax(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        p = F.softmax(x.flatten(2), -1).view(b, c, h, w)
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        ey = (p.sum(3) * ys).sum(2)
        ex = (p.sum(2) * xs).sum(2)
        return torch.cat([ex, ey], 1)


class CamEncoder(nn.Module):
    def __init__(self, cin=9):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, 32, 5, 2, 2), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.ReLU(),
            nn.Conv2d(64, 96, 3, 1, 1), nn.GroupNorm(8, 96), nn.ReLU(),
            nn.Conv2d(96, 96, 3, 2, 1), nn.GroupNorm(8, 96), nn.ReLU(),
            nn.Conv2d(96, 96, 3, 1, 1),
        )
        self.ss = SpatialSoftmax()
        self.pool_fc = nn.Linear(96, 64)

    def forward(self, x):
        f = self.net(x)
        return torch.cat([self.ss(f), F.relu(self.pool_fc(f.mean((2, 3))))], 1)  # 192+64


class RGBPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.ModuleList([CamEncoder(3 * len(HIST)) for _ in range(3)])
        self.head = nn.Sequential(
            nn.Linear(3 * 256, 512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, K * 6))
        self.register_buffer("a_mean", torch.zeros(6))
        self.register_buffer("a_std", torch.ones(6))

    def forward(self, frames):
        # frames: (B, 3, T, H, W, 3) uint8 or float
        x = frames.float() / 255.0 - 0.5
        b, c, t, h, w, _ = x.shape
        x = x.permute(0, 1, 2, 5, 3, 4).reshape(b, c, t * 3, h, w)
        z = torch.cat([self.enc[i](x[:, i]) for i in range(3)], 1)
        return self.head(z).view(b, K, 6)

    def act(self, frames):
        """frames numpy (3, T, H, W, 3) -> first action in physical units."""
        with torch.no_grad():
            y = self(torch.as_tensor(frames)[None])[0]
            return (y * self.a_std + self.a_mean).numpy()
