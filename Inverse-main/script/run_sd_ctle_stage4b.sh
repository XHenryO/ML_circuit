#!/usr/bin/env bash
# Single launch/resume command. Preserve Cadence libraries for OCEAN/Spectre,
# but do not expose them to the system Python/NumPy interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${LD_LIBRARY_PATH+x} ]]; then export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"; fi
if [[ ${LD_PRELOAD+x} ]]; then export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"; fi
export CTLE_PYTHON="${CTLE_PYTHON:-python3}"
mode="${1:-run}"
case "$mode" in run|plan|status|verify|cleanup|finalize) ;; *) echo "Usage: $0 [run|plan|status|verify|cleanup|finalize]" >&2; exit 2;; esac
[[ $# -le 1 ]] || exit 2
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD "$CTLE_PYTHON" script/sd_ctle_stage4b.py "$mode"
