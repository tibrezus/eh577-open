# Corpus protocol — collecting EH577 frames

Frames captured by `tools/capture_frames` are **biometric data**. They stay
on your machine, under `captures/` (gitignored, guarded by a pre-commit hook
and a CI job — committing them is designed to fail). Everything downstream
(eval harness #2, deep-descriptor training #4) reads this layout.

## Layout

```
captures/
├── index-s1/           # one dir per (finger, session)
│   ├── index-s1_000.pgm    # P5, 70x57, quality-gated
│   ├── index-s1_001.pgm
│   └── manifest.json       # metadata only (counts, gate stats, date)
├── index-s2/
├── middle-s1/
└── ...
```

Label format: `<finger>-s<session>` — finger `[a-z0-9]+`, session a number.
A "session" is one continuous visit to the sensor: finger down, small
repositionings while frames are captured, finger up. **Sessions are the unit
that matters** — cross-session matching ( enroll from s1, verify from s2 )
is exactly what kills generic matchers on this sensor, so the corpus must
contain several sessions per finger.

## Protocol

| parameter | value |
|---|---|
| fingers | ≥ 3 (e.g. index, middle, ring of one hand + a thumb) |
| sessions per finger | ≥ 4 (each = a separate lift-and-return visit) |
| novel frames per session | **≥ 10** — measured: a held finger yields only
  1–12 novel frames from 30 polls (median 3, best 12), so this target
  needs deliberate repositioning between keeps. Prefer MORE SESSIONS over more
  frames per session (a session is ~1 press) |
| placement | vary: center, edges, slight tilts, different pressure — the novelty gate below turns this from advice into a requirement |
| timing | take sessions hours apart or on different days when possible |

Per session:

```sh
cc -O2 -Wall -o capture_frames tools/capture_frames.c -lusb-1.0 -lm   # once
./capture_frames index-s1 --count 40        # press & hold, reposition slowly
./capture_frames index-s2 --count 40        # lift fully, then start s2
```

The tool polls gently (~700 ms cadence — the analog capture-arm degrades
under rapid cycling) and **quality-gates every frame**: mean level in
[15, 250], stddev ≥ 12 (ridge texture present), saturation < 30%. Rejected
frames are counted and reported, never saved. A session ends with a
`manifest.json` (counts, gate stats, date — no biometric content).

## Novelty gate — frames must be distinct placements

**Measured on our own corpus** (`tools/measure_press_independence.py`): at the
gentle cadence a *held* finger yields frames at **p50 +0.987** raw cosine,
while cross-session same-finger pairs sit at p90 **+0.124**. So one session of
30 gated frames is **~1 continuous press**: the 360-frame corpus is **~54
distinct placements** (48 at threshold 0.75, 82 at 0.98 — the count is
insensitive to the threshold, the redundancy is not).

Consequence for reading any eval number: frame count is not evidence count.
`eval_real.py` already scores cross-session pairs only, so its d′/EER are
not inflated by this — but corpus *growth* only helps if it adds sessions
and placements.

`capture_frames` enforces it: a frame is kept only when its cosine against
**every** frame already kept in the session is below `--novelty` (default
**0.90**; `--novelty 0` restores the old keep-everything behaviour). 0.90 sits
in the middle of a very wide gap (0.987 within-press vs 0.124 cross-session),
so it cannot suppress a genuinely new placement. Expect fewer, slower keeps:
a steady held finger earns ~1 novel frame, and running out of polls means
*reposition or lift*, not *poll faster*.

## Privacy rules

1. Corpus lives only under `captures/` (or an explicit `--out` dir you own).
2. Never commit, sync, or upload PGM/raw frames. `.gitignore` blocks the
   default paths; `tools/check-no-biometrics.sh` is wired as a pre-commit
   hook (`git config core.hooksPath .githooks`) **and** as a CI job, so
   biometric-looking files cannot enter the repository by accident.
3. Backups of `captures/` belong only on storage you control.
4. If you ever share eval *results*, share the report (scores/metrics), not
   the frames.
