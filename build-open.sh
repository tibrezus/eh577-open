#!/usr/bin/env bash
# build-open.sh — graft the open EH577 driver + open matcher into an upstream
# libfprint tree and build. Distros' libfprint is never touched; the result is
# a standalone libfprint-2.so usable side-by-side (see eh577-install pattern).
#
#   ./build-open.sh                      # clone pinned libfprint, build
#   LIBFPRINT_REF=master ./build-open.sh # forward-compat check
#   LIBFPRINT_TREE=/path/to/checkout ./build-open.sh   # reuse an existing tree
#
# No vendor DLL is needed: the matcher (matchers/) is fully open.
set -euo pipefail
cd "$(dirname "$0")"

LIBFPRINT_REF="${LIBFPRINT_REF:-v1.94.10}"
LFP="${LIBFPRINT_TREE:-$PWD/libfprint}"

for f in driver/eh577.c driver/eh577_init.h driver/eh577_matcher.h \
         matchers/matcher_poc.c matchers/poc_match.c matchers/poc_match.h; do
  [ -f "$f" ] || { echo "!! missing $f"; exit 1; }
done

if [ ! -d "$LFP" ]; then
  echo "==> cloning upstream libfprint @ $LIBFPRINT_REF"
  git clone --depth 1 --branch "$LIBFPRINT_REF" \
      https://gitlab.freedesktop.org/libfprint/libfprint.git "$LFP"
fi

echo "==> installing open driver + matcher files into the tree"
cp driver/eh577.c driver/eh577_init.h driver/eh577_matcher.h \
   matchers/matcher_poc.c matchers/poc_match.c matchers/poc_match.h \
   "$LFP/libfprint/drivers/"

echo "==> registering the driver in meson"
python3 - "$LFP/libfprint/meson.build" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read()
entry = "driver_sources = {\n    'eh577' : [ 'drivers/eh577.c', 'drivers/eh577_matcher.h', 'drivers/matcher_poc.c', 'drivers/poc_match.c' ],"
if "'eh577'" not in s:
    s = s.replace("driver_sources = {", entry, 1)
    open(f, "w").write(s)
    print("    injected eh577 (open) into driver_sources")
elif "'matcher_poc.c'" not in s:
    import re
    s = re.sub(r"'eh577'\s*:\s*\[[^\]]*\]",
               "'eh577' : [ 'drivers/eh577.c', 'drivers/eh577_matcher.h', 'drivers/matcher_poc.c', 'drivers/poc_match.c' ]",
               s, count=1)
    open(f, "w").write(s)
    print("    replaced existing eh577 entry with the open-matcher file list")
else:
    print("    eh577 (open) already present")
PY

echo "==> configuring + building (only the eh577 driver)"
RECONF=""; [ -d "$LFP/build" ] && RECONF="--reconfigure"
meson setup "$LFP/build" "$LFP" $RECONF \
    -Ddrivers=eh577 -Dgtk-examples=false -Ddoc=false -Dintrospection=false >/dev/null
ninja -C "$LFP/build" libfprint/libfprint-2.so.2.0.0 examples/enroll examples/verify

echo
echo "Built: $LFP/build/libfprint/libfprint-2.so.2.0.0  (open matcher, no vendor engine)"
echo "Test without installing (device must be present):"
echo "  LD_LIBRARY_PATH=$LFP/build/libfprint $LFP/build/examples/enroll"
