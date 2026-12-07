#!/usr/bin/env python3
"""export.py — torch state_dict -> raw fp32 weight binary for the C runtime.

Layout (little-endian fp32, documented for runtime/embed.c):
  conv1.w  [16,1,3,3]     bn1.g [16] bn1.b [16] bn1.rm [16] bn1.rv [16]
  conv2.w  [32,16,3,3]    bn2.* [32]
  conv3.w  [64,32,3,3]    bn3.* [64]
  conv4.w  [128,64,3,3]   bn4.* [128]
  fc.w     [128,128]
Every tensor serialized in C row-major order (torch's native contiguous
order) preceded by an ASCII header naming each tensor and its element
count, terminated by a 4-zero sentinel.
"""
import sys

import numpy as np
import torch

# (state_dict key, logical runtime name)
ORDER = [
    ("0.weight", "conv1.weight"),
    ("1.weight", "bn1.weight"), ("1.bias", "bn1.bias"),
    ("1.running_mean", "bn1.running_mean"), ("1.running_var", "bn1.running_var"),
    ("4.weight", "conv2.weight"),
    ("5.weight", "bn2.weight"), ("5.bias", "bn2.bias"),
    ("5.running_mean", "bn2.running_mean"), ("5.running_var", "bn2.running_var"),
    ("8.weight", "conv3.weight"),
    ("9.weight", "bn3.weight"), ("9.bias", "bn3.bias"),
    ("9.running_mean", "bn3.running_mean"), ("9.running_var", "bn3.running_var"),
    ("12.weight", "conv4.weight"),
    ("13.weight", "bn4.weight"), ("13.bias", "bn4.bias"),
    ("13.running_mean", "bn4.running_mean"), ("13.running_var", "bn4.running_var"),
    ("17.weight", "fc.weight"),
]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "training/runs/model.pt"
    dst = sys.argv[2] if len(sys.argv) > 2 else "training/runs/embed.f32.bin"
    sd = torch.load(src, map_location="cpu", weights_only=True)
    header = "EH577EMBED1\n"
    parts = []
    for key, name in ORDER:
        arr = sd[key].contiguous().numpy().astype(np.float32)
        header += f"{name} {arr.size}\n"
        parts.append(arr.tobytes())
    total = sum(sd[k].numel() for k, _ in ORDER)
    with open(dst, "wb") as f:
        f.write(header.encode() + b"\0\0\0\0")   # 4B sentinel ends the header
        for p in parts:
            f.write(p)
    print(f"wrote {dst}: {total} fp32 params ({total * 4 / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
