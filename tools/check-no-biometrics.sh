#!/usr/bin/env bash
# check-no-biometrics.sh — hard guard: biometric frame data must never be
# tracked in this repository. Corpus captures live under captures/ (or
# corpus/), which are .gitignore'd; this script is the second line of defense
# for anything that would slip past ignore rules (force-added files, renamed
# extensions).
#
# Used two ways:
#   - CI job:  bash tools/check-no-biometrics.sh          (checks tracked files)
#   - pre-commit hook:  bash tools/check-no-biometrics.sh --staged
#                      (checks what is about to be committed)
# Enable the hook after cloning:  git config core.hooksPath .githooks
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--staged" ]; then
  LIST=$(git diff --cached --name-only)
else
  LIST=$(git ls-files)
fi

BAD=$(printf '%s\n' "$LIST" | grep -E '(^|/)(captures|corpus)/|\.(pgm|ppm|raw|wsq|iso19794|iso3785|ansi378|bin|dat|frame|frames)$' \
  || true)

if [ -n "$BAD" ]; then
  echo "============================================================="
  echo "  PRIVACY GUARD: biometric-looking files detected!"
  echo "============================================================="
  printf '%s\n' "$BAD"
  echo ""
  echo "Fingerprint frames are biometric data. They must NEVER be"
  echo "committed to this repository — keep them under captures/."
  echo "If a file above is a false positive, adjust the pattern in"
  echo "tools/check-no-biometrics.sh instead of bypassing this guard."
  exit 1
fi

echo "privacy-guard OK: no biometric-looking files $([ "${1:-}" = --staged ] && echo staged || echo tracked)"
