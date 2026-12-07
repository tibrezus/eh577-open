#!/usr/bin/env bash
# build-open.sh — graft the open EH577 driver + open matcher into an upstream
# libfprint tree and build. Distros' libfprint is never touched; the result is
# a standalone libfprint-2.so usable side-by-side (see eh577-install pattern).
#
#   ./build-open.sh                      # clone pinned libfprint, build
#   LIBFPRINT_REF=master ./build-open.sh # forward-compat check
#   LIBFPRINT_TREE=/path/to/checkout ./build-open.sh   # reuse an existing tree
#   EH577_BACKEND=embed ./build-open.sh # deep-descriptor matcher instead of
#                               # the BLPOC baseline (needs embed.f32.bin
#                               # at /usr/local/share/eh577/ or EH577_OPEN_MODEL)
#
# No vendor DLL is needed: the matcher (matchers/) is fully open.
set -euo pipefail
cd "$(dirname "$0")"

LIBFPRINT_REF="${LIBFPRINT_REF:-v1.94.10}"
LFP="${LIBFPRINT_TREE:-$PWD/libfprint}"

BACKEND="${EH577_BACKEND:-poc}"
for f in driver/eh577.c driver/eh577_init.h driver/eh577_matcher.h \
         matchers/matcher_poc.c matchers/matcher_embed.c matchers/poc_match.c \
         matchers/poc_match.h runtime/embed.c runtime/embed.h; do
  [ -f "$f" ] || { echo "!! missing $f"; exit 1; }
done
# embed backend loads weights at runtime from $EH577_OPEN_MODEL or
# /usr/local/share/eh577/embed.f32.bin (training/export.py output).

if [ ! -d "$LFP" ]; then
  echo "==> cloning upstream libfprint @ $LIBFPRINT_REF"
  git clone --depth 1 --branch "$LIBFPRINT_REF" \
      https://gitlab.freedesktop.org/libfprint/libfprint.git "$LFP"
fi

echo "==> installing open driver + matcher files into the tree"
cp driver/eh577.c driver/eh577_init.h driver/eh577_matcher.h \
   matchers/matcher_poc.c matchers/matcher_embed.c matchers/poc_match.c matchers/poc_match.h \
   "$LFP/libfprint/drivers/"
cp runtime/embed.c runtime/embed.h "$LFP/libfprint/drivers/"

echo "==> registering the driver in meson (backend: $BACKEND)"
python3 - "$LFP/libfprint/meson.build" "$BACKEND" <<'PY'
import re, sys
f, backend = sys.argv[1], sys.argv[2]
s = open(f).read()
srcs = ["drivers/eh577.c", "drivers/eh577_matcher.h",
        "drivers/matcher_%s.c" % backend, "drivers/poc_match.c"]
if backend == "embed":
    srcs += ["drivers/embed.c"]
entry = "    'eh577' : [ " + ", ".join("'%s'" % x for x in srcs) + " ],"
if "'eh577'" not in s:
    s = s.replace("driver_sources = {", "driver_sources = {\n" + entry, 1)
    print("    injected eh577 (%s) into driver_sources" % backend)
elif not re.search(r"'eh577'\s*:\s*\[[^\]]*matcher_%s\.c" % backend, s):
    s = re.sub(r"'eh577'\s*:\s*\[[^\]]*\]",
               "'eh577' : [ " + ", ".join("'%s'" % x for x in srcs) + " ]", s,
               count=1)
    print("    replaced existing eh577 entry (open %s matcher)" % backend)
else:
    print("    eh577 (open %s) already present" % backend)
open(f, "w").write(s)
PY

echo "==> configuring + building (only the eh577 driver)"
RECONF=""; [ -d "$LFP/build" ] && RECONF="--reconfigure"
meson setup "$LFP/build" "$LFP" $RECONF \
    -Ddrivers=eh577 -Dgtk-examples=false -Ddoc=false -Dintrospection=false
ninja -C "$LFP/build" libfprint/libfprint-2.so.2.0.0 examples/enroll examples/verify

echo
echo "Built: $LFP/build/libfprint/libfprint-2.so.2.0.0  (open matcher, no vendor engine)"
echo "Test without installing (device must be present):"
echo "  LD_LIBRARY_PATH=$LFP/build/libfprint $LFP/build/examples/enroll"
