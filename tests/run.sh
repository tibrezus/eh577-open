#!/usr/bin/env bash
# run.sh — build and run the device-free matcher unit tests + eval-harness
# selftest. Used locally and by CI (no sensor needed).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

cc -O2 -Wall -Wextra \
   -I matchers -I driver \
   tests/test_matcher.c matchers/matcher_poc.c matchers/poc_match.c \
   -lm -o "$OUT/test_matcher"

"$OUT/test_matcher"

# score_poc must build standalone and score a self-pair at ~1.0.
cc -O2 -Wall -Wextra -I matchers \
   tools/score_poc.c matchers/poc_match.c -lm -o "$OUT/score_poc"

python3 - "$OUT" <<'PY'
import math, subprocess, sys, os
out = sys.argv[1]
def lcg_noise(seed, sigma, n):
    rng, out = seed, []
    for _ in range(n):
        rng = (1103515245 * rng + 12345) % (1 << 31)
        out.append((rng % 2001 - 1000) / 100.0 * sigma)  # ~±10*sigma
    return out

base_noise = lcg_noise(777, 1.0, 70*57)   # shared broadband ridge texture
img = bytearray(70*57)
for y in range(57):
    for x in range(70):
        v = (128 + 60*math.sin(2*math.pi*(x*5/70 + y*4/57))
             + base_noise[y*70+x])
        img[y*70+x] = max(0, min(255, int(v)))
pgm = b"P5\n70 57\n255\n" + bytes(img)
a, b = os.path.join(out, "a.pgm"), os.path.join(out, "b.pgm")
na, nb = lcg_noise(111, 0.4, 70*57), lcg_noise(222, 0.4, 70*57)
img_a = bytearray(max(0, min(255, img[i] + int(na[i]))) for i in range(len(img)))
img_b = bytearray(max(0, min(255, img[i] + int(nb[i]))) for i in range(len(img)))
open(a, "wb").write(b"P5\n70 57\n255\n" + bytes(img_a))
open(b, "wb").write(b"P5\n70 57\n255\n" + bytes(img_b))
pairs = f"{a} {a}\n{a} {b}\n"
r = subprocess.run([os.path.join(out, "score_poc")], input=pairs,
                   capture_output=True, text=True)
s = [float(x) for x in r.stdout.split()]
assert r.returncode == 0 and len(s) == 2, r
assert s[0] > 0.99, f"self-pair peak {s[0]}"
assert s[1] > 0.5, f"perturbed-pair peak {s[1]}"
print(f"score_poc smoke: self={s[0]:.3f} perturbed={s[1]:.3f}")
PY

# eval harness plumbing (synthetic corpus, no biometrics)
SCORE_POC="$OUT/score_poc" python3 eval/corpus_eval.py --selftest

# deep-descriptor backend: synthetic weights (exact export layout), device-free
cc -O2 -Wall -Wextra -I matchers -I runtime -I driver \
   tests/test_embed_matcher.c matchers/matcher_embed.c runtime/embed.c \
   matchers/poc_match.c -lm -o "$OUT/test_embed_matcher"

python3 runtime/make_synth_weights.py "$OUT/embed_synth.f32.bin"
# two processes: the runtime caches weight loading (including failure) per
# process, so the fail-closed half runs standalone first.
"$OUT/test_embed_matcher" no-weights
EH577_TEST_MODEL="$OUT/embed_synth.f32.bin" "$OUT/test_embed_matcher"
