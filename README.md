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
matchers/   matcher backends behind the API:
              matcher_poc.c  BLPOC baseline (works, NOT security-grade yet)
tools/      capture_frames — corpus collection + CI device smoke (no libfprint needed)
tests/      device-free unit tests (matcher mechanics, blob round-trip)
docs/       protocol notes, matcher roadmap, evaluation references
```

## Status

| Piece | State |
|---|---|
| USB transport / init / frame capture | **solid** — proven protocol (EH575 family), 99-command init, arm/grab/disarm |
| libfprint integration (enroll/verify flows) | **works** — both with the vendor matcher and the open baseline |
| Open matcher: BLPOC baseline | **mechanics solid, security NO** — fine same-session, degrades cross-session (EER ~35–38% in the reference evaluation) |
| Open matcher: deep-descriptor | **roadmap** — see [docs/matcher-roadmap.md](docs/matcher-roadmap.md); the same `eh577_matcher.h` API, drop-in backend |

**TL;DR:** capture is production-quality, the baseline matcher is an honest
research baseline. Until a security-grade open matcher lands, use
[OMGrant's vendor-matcher driver](https://github.com/OMGrant/eh577-libfprint)
for daily auth and treat this repo as the open path forward.

## Build (CI-verified against libfprint v1.94.10 and master)

```sh
./build-open.sh          # clones pinned libfprint, grafts driver, builds
bash tests/run.sh        # device-free matcher unit tests
LIBFPRINT_REF=master ./build-open.sh   # forward-compat check
```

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

The deep-descriptor matcher needs real EH577 frames. Collect yours:

```sh
mkdir -p captures
cc -O2 -Wall -o capture_frames tools/capture_frames.c -lusb-1.0
./capture_frames my-index --count 40 --out captures   # one press session
# lift finger, repeat in a new session (labels: my-index-2, ...)
```

Sessions must be *separate presses* — cross-session data is exactly what
kills the baseline matcher and what the deep matcher must solve. Frames are
biometric data: keep them local, never commit them (`.gitignore`d here).

## CI

GitHub Actions on **self-hosted runners** (`.github/workflows/ci.yml`):

- `build (libfprint v1.94.10 | master)` — unit tests + graft-build matrix
- `device-smoke` — on runners **with the sensor attached**: real USB claim,
  full 99-command init, frame drains; no finger press required

## License

LGPL-2.1-or-later. See [LICENSE](LICENSE) and per-file headers for
attribution (Grant Garrison's capture code and poc_match; adaptations by
Tiberiu Rezus).
