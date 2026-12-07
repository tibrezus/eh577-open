#!/usr/bin/env python3
"""make_synth_weights.py — header-valid synthetic embed.f32.bin for CI.

Produces the EXACT export layout (names, counts, fp32 LE) with random
values, so runtime/embed.c's header validation and forward pass run
without any trained weights. Trained weights stay local (like all
training artifacts); shipping model binaries in-repo is a later
decision (see docs/matcher-roadmap.md).
"""
import numpy as np

ORDER = [
    ("conv1.weight", (16, 1, 3, 3)),
    ("bn1.weight", (16,)), ("bn1.bias", (16,)),
    ("bn1.running_mean", (16,)), ("bn1.running_var", (16,)),
    ("conv2.weight", (32, 16, 3, 3)),
    ("bn2.weight", (32,)), ("bn2.bias", (32,)),
    ("bn2.running_mean", (32,)), ("bn2.running_var", (32,)),
    ("conv3.weight", (64, 32, 3, 3)),
    ("bn3.weight", (64,)), ("bn3.bias", (64,)),
    ("bn3.running_mean", (64,)), ("bn3.running_var", (64,)),
    ("conv4.weight", (128, 64, 3, 3)),
    ("bn4.weight", (128,)), ("bn4.bias", (128,)),
    ("bn4.running_mean", (128,)), ("bn4.running_var", (128,)),
    ("fc.weight", (128, 128)),
]


def main():
    import sys
    dst = sys.argv[1] if len(sys.argv) > 1 else "/tmp/embed_synth.f32.bin"
    rng = np.random.default_rng(20261207)
    header = "EH577EMBED1\n"
    parts = []
    for name, shape in ORDER:
        arr = rng.standard_normal(shape).astype(np.float32)
        if name.endswith("running_var"):
            arr = np.abs(arr) + 0.1          # positive variance
        header += f"{name} {arr.size}\n"
        parts.append(arr.tobytes())
    with open(dst, "wb") as f:
        f.write(header.encode() + b"\0\0\0\0")
        for p in parts:
            f.write(p)
    print(f"wrote {dst}: {sum(np.prod(s) for _, s in ORDER)} fp32 params "
          f"({sum(np.prod(s) for _, s in ORDER) * 4 // 1024} KiB)")


if __name__ == "__main__":
    main()
