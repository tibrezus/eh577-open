# eh577-open

Fully **open-source Linux driver** for the EgisTec EH577 fingerprint sensor
(USB `1c7a:0577`, LighTuning Technology) — a tiny 70×57 px *press-type*
"Windows Hello only" reader (e.g. the chassis power button on the Beelink
GTR9 Pro). Native libfprint capture, **no vendor binaries**, matcher behind a
pluggable interface.

Built on the LGPL capture/transport work of
[OMGrant/eh577-libfprint](https://github.com/OMGrant/eh577-libfprint) and the
protocol reverse-engineering of
[championswimmer/libfprint-eh577](https://github.com/championswimmer/libfprint-eh577) —
but it **ships zero vendor bytes** (no EgisTec DLL, no Microsoft downloads).

```
driver/     libfprint driver (capture/transport) + eh577_matcher.h API
matchers/   matcher backends behind the API (pick one at build time):
              matcher_poc.c  BLPOC baseline (works, NOT security-grade yet)
              matcher_embed.c deep-descriptor backend + runtime/embed.c (C
                             inference, 446 KiB weights, experimental)
tools/      capture_frames — corpus collection + CI device smoke; score_poc — BLPOC pair scorer
            eval/corpus_eval.py — EER/d′/FAR harness over a local corpus
tests/      device-free unit tests (matcher mechanics, blob round-trip, scorer smoke)
docs/       protocol notes, matcher roadmap, evaluation references
```

## Status

| Piece | State |
|---|---|
| USB transport / init / frame capture | **solid** — proven protocol (EH575 family), 99-command init, arm/grab/disarm |
| libfprint integration (enroll/verify flows) | **works** — both with the vendor matcher and the open baseline |
| Open matcher: BLPOC baseline | **mechanics solid, security NO** — within-press d′=5.2 but cross-press collapses to chance (d′=0.4, EER ~30%) — **[measured, eval/report.md](eval/report.md)** |
| Open matcher: deep-descriptor | **built, experimental, security NO** — `EH577_BACKEND=embed`, gallery-best d′=0.96 / EER 25.8% on our corpus (bar is FAR≤5%); duplicate gate already beats BLPOC (0.1% false-dup). Numbers in [training/STATUS.md](training/STATUS.md) |

**TL;DR:** capture is production-quality, the baseline matcher is an honest
research baseline. Until a security-grade open matcher lands, use
[OMGrant's vendor-matcher driver](https://github.com/OMGrant/eh577-libfprint)
for daily auth and treat this repo as the open path forward.

## Build (CI-verified against libfprint v1.94.10 and master)

```sh
./build-open.sh          # clones pinned libfprint, grafts driver, builds
bash tests/run.sh        # device-free matcher unit tests
LIBFPRINT_REF=master ./build-open.sh   # forward-compat check
EH577_BACKEND=embed ./build-open.sh    # deep-descriptor matcher instead
```

The `embed` backend needs weights at runtime (they are training output, not
in this repo): point `EH577_OPEN_MODEL` at `training/runs/embed.f32.bin`
from `python3 training/export.py`, or install it to
`/usr/local/share/eh577/embed.f32.bin`. Without weights the matcher fails
closed — it never quietly falls back to the BLPOC path.

Result: `libfprint/build/libfprint/libfprint-2.so.2.0.0` — a side-by-side
libfprint you can point `fprintd` at (systemd drop-in with
`LD_LIBRARY_PATH`), exactly like the vendor-matcher driver does, except
nothing proprietary is loaded.

Install side-by-side (distro libfprint untouched):

```sh
sudo mkdir -p /usr/local/lib/eh577-open
sudo install -m0755 libfprint/build/libfprint/libfprint-2.so.2.0.0 \
     /usr/local/lib/eh577-open/libfprint-2.so.2.0.0
sudo ln -sf libfprint-2.so.2.0.0 /usr/local/lib/eh577-open/libfprint-2.so.2
sudo tee /etc/systemd/system/fprintd.service.d/eh577-open.conf >/dev/null <<'EOF'
[Service]
Environment=LD_LIBRARY_PATH=/usr/local/lib/eh577-open
EOF
sudo systemctl daemon-reload && sudo systemctl restart fprintd
```

Uninstall = delete the two files + the drop-in.

## Corpus collection (help the matcher!)

The deep-descriptor matcher needs real EH577 frames — collected under the
protocol in [docs/corpus.md](docs/corpus.md). Quickstart:

```sh
cc -O2 -Wall -o capture_frames tools/capture_frames.c -lusb-1.0 -lm
./capture_frames index-s1 --count 40   # finger-s1, press & hold, reposition slowly
```

Frames are **biometric data**: they stay under `captures/` (gitignored) and
are guarded against commits by a pre-commit hook + CI job
(`tools/check-no-biometrics.sh`).

## Evaluation (thresholds from data, not vibes)

With a local corpus in `captures/`:

```sh
cc -O2 -I matchers -o score_poc tools/score_poc.c matchers/poc_match.c -lm
python3 eval/corpus_eval.py --corpus captures --sweep 8,12,16,24,32,48 \
        --max-pairs 500 --out eval/report.md
python3 eval/corpus_eval.py --selftest        # no corpus needed
```

Measured verdict ([eval/report.md](eval/report.md)): enroll-time duplicate
detection is solid (`DUP_TH` FAR 0.0% / FRR 11% within-press); **cross-press
authentication is not calibratable on BLPOC** — genuine and impostor
distributions overlap (d′ 0.4). That measurement is the case for the
deep-descriptor backend ([issue #4](../../issues/4)).

## CI

GitHub Actions on **self-hosted runners** (`.github/workflows/ci.yml`):

- `build (libfprint v1.94.10 | master)` — unit tests + scorer smoke + eval
  selftest + graft-build matrix
- `runtime-bench` — compiles the C embedding runtime (`runtime/`), loads a
  synthetic weight blob (header validation must reject a wrong one), checks
  embedding self-consistency + per-frame timing
- `device-smoke` — on runners **with the sensor attached**: real USB claim,
  full 99-command init, frame drains; no finger press required

## License

LGPL-2.1-or-later. See [LICENSE](LICENSE) and per-file headers for
attribution (Grant Garrison's capture code and poc_match; adaptations by
Tiberiu Rezus).
