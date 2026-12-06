#!/usr/bin/env bash
# run.sh — build and run the device-free matcher unit tests.
# Used locally and by CI (no sensor needed).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

cc -O2 -Wall -Wextra \
   -I matchers -I driver \
   tests/test_matcher.c matchers/matcher_poc.c matchers/poc_match.c \
   -lm -o "$OUT/test_matcher"

"$OUT/test_matcher"
