"""Small CNN next-frame predictor for 32×32 wheel videos, trained on CPU (owner: S3).

torch is imported lazily inside the functions (contract §1).

Architecture (a small U-Net): input = CTX = 4 frames + 2 CoordConv channels (x, y in [-1, 1]) -> 6 channels;
encoder 6→32 (32²) → 64 (16², stride 2) → 64 (8², stride 2) → two 3×3 convs at 8²; decoder: upsample ×2 + conv
64→32 (16², concatenated with the 16² skip) → upsample ×2 + conv 32→32 (32², concatenated with the 32² skip)
→ 1×1 conv → sigmoid. All 3×3 convs with ReLU. The coordinate channels let the translation-equivariant conv
stack know where the wheel centre is, which rotation (a position-dependent motion field) needs.
"""
from __future__ import annotations

import time

import numpy as np

CTX = 4


def build_model(ctx: int = CTX, width: int = 32):
    import torch
    from torch import nn

    def block(cin, cout, stride=1):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=stride, padding=1), nn.ReLU(inplace=True))

    class WheelUNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            self.e1 = nn.Sequential(block(ctx + 2, w), block(w, w))           # 32²
            self.e2 = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))  # 16²
            self.e3 = nn.Sequential(block(2 * w, 2 * w, 2), block(2 * w, 2 * w), block(2 * w, 2 * w))  # 8²
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.d2 = nn.Sequential(block(4 * w, 2 * w), block(2 * w, w))     # 16²
            self.d1 = nn.Sequential(block(2 * w, w), block(w, w))             # 32²
            self.out = nn.Conv2d(w, 1, 1)
            self.coords = None

        def forward(self, x):
            b, _, h, wd = x.shape
            if self.coords is None or self.coords.shape[-1] != wd:
                ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, wd), indexing="ij")
                self.coords = torch.stack([xs, ys])[None]
            x = torch.cat([x, self.coords.to(x).expand(b, -1, -1, -1)], 1)
            s1 = self.e1(x)
            s2 = self.e2(s1)
            z = self.e3(s2)
            u2 = self.d2(torch.cat([self.up(z), s2], 1))
            u1 = self.d1(torch.cat([self.up(u2), s1], 1))
            return torch.sigmoid(self.out(u1))

    return WheelUNet()


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def train_model(X: np.ndarray, Y: np.ndarray, Xv: np.ndarray, Yv: np.ndarray, epochs: int = 12,
                batch: int = 128, lr: float = 2e-3, seed: int = 0, threads: int = 4, log=print):
    """Adam + MSE with a cosine learning-rate schedule. Returns (model, history) where history has per-epoch
    ``train_loss`` (mean over the epoch's minibatches) and ``val_loss`` (on Xv, Yv), and ``seconds``."""
    import torch

    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    model = build_model(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    g = torch.Generator().manual_seed(seed)
    hist = {"train_loss": [], "val_loss": []}
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        tot, nb = 0.0, 0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            loss = torch.mean((model(Xt[idx]) - Yt[idx]) ** 2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            nb += 1
        hist["train_loss"].append(tot / nb)
        hist["val_loss"].append(eval_loss(model, Xv, Yv))
        log(f"  epoch {ep + 1}/{epochs}: train {hist['train_loss'][-1]:.5f}  val {hist['val_loss'][-1]:.5f}"
            f"  ({time.time() - t0:.0f}s)")
    hist["seconds"] = time.time() - t0
    return model, hist


def predict(model, X: np.ndarray, batch: int = 512) -> np.ndarray:
    """X float32 [n, ctx, H, W] -> predicted next frame float32 [n, H, W]."""
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch], np.float32))).numpy()[:, 0])
    return np.concatenate(out)


def eval_loss(model, X: np.ndarray, Y: np.ndarray) -> float:
    P = predict(model, X)
    return float(np.mean((P - Y[:, 0]) ** 2))
