#!/usr/bin/env python3
"""make_synth_weights.py — header-valid synthetic embed.f32.bin for CI.

Produces the EXACT export layout (names, counts, fp32 LE) with pseudo-random
values, so runtime/embed.c's header validation and forward pass run
without any trained weights. stdlib-only (ARC pods have no numpy).
Trained weights stay local (like all training artifacts); shipping model
binaries in-repo is a later decision (see docs/matcher-roadmap.md).
"""
import struct
import sys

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


def lcg_floats(n, seed):
    s = seed
    for _ in range(n):
        s = (1103515245 * s + 12345) % (1 << 31)
        yield (s % 2001 - 1000) / 1000.0 * 0.05   # small values, ~±0.05


def main():
    dst = sys.argv[1] if len(sys.argv) > 1 else "/tmp/embed_synth.f32.bin"
    header = "EH577EMBED1\n"
    parts = []
    total = 0
    for i, (name, shape) in enumerate(ORDER):
        n = 1
        for d in shape:
            n *= d
        total += n
        vals = list(lcg_floats(n, 20261207 + i))
        if name.endswith("running_var"):
            vals = [abs(v) + 0.1 for v in vals]   # positive variance
        header += f"{name} {n}\n"
        parts.append(struct.pack(f"<{n}f", *vals))
    with open(dst, "wb") as f:
        f.write(header.encode() + b"\0\0\0\0")
        for p in parts:
            f.write(p)
    print(f"wrote {dst}: {total} fp32 params ({total * 4 // 1024} KiB)")


if __name__ == "__main__":
    main()
