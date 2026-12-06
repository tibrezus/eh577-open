"""model.py — the EH577 deep-descriptor embedding network.

Design constraints (from issue #4 and docs/matcher-roadmap.md):
  - fixed-length embedding, cosine score on-device
  - must survive translation to a hand-rolled C runtime: plain
    conv3x3 + BN + ReLU + maxpool + global-avg-pool + fc, fixed shapes,
    no exotic ops (no attention, no grouped/strided tricks)
  - small enough to ship in-repo: ~97K params (~388 KB fp32)
  - input is the flattened 57x70 frame the driver already produces

L2-normalized 128-d output -> cosine similarity == dot product.
"""
import numpy as np

FRAME_W, FRAME_H = 70, 57
EMBED_DIM = 128

# layer plan mirrors the weight export order used by the C runtime
PLAN = [
    ("conv", 1, 16), ("bn", 16), ("relu",), ("pool",),
    ("conv", 16, 32), ("bn", 32), ("relu",), ("pool",),
    ("conv", 32, 64), ("bn", 64), ("relu",), ("pool",),
    ("conv", 64, 128), ("bn", 128), ("relu",),
    ("gap",), ("fc", 128, 128),
]


def build():
    import torch.nn as nn

    def block(cin, cout):
        return [
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        ]

    net = nn.Sequential(
        *block(1, 16), nn.MaxPool2d(2),       # 28x35
        *block(16, 32), nn.MaxPool2d(2),      # 14x17
        *block(32, 64), nn.MaxPool2d(2),      # 7x8
        *block(64, 128),                      # 7x8
        nn.AdaptiveAvgPool2d(1),              # gap
        nn.Flatten(),
        nn.Linear(128, 128, bias=False),
    )
    return net


def embed(model, crops_u8):
    """numpy uint8 [N,57,70] -> L2-normalized embeddings [N,128] (torch eval)."""
    import torch
    x = torch.from_numpy(crops_u8.astype(np.float32) / 255.0)
    x = (x.unsqueeze(1) - 0.5019) / 0.29   # ~unit-ish normalization
    with torch.no_grad():
        z = model(x)
    z = torch.nn.functional.normalize(z, dim=1)
    return z.numpy()
