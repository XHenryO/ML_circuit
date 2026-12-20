#!/usr/bin/env bash
# Run from Inverse-main or any working directory. OCEAN is managed by Python.
set -euo pipefail
cd "$(dirname "$0")/.."
# Save even empty values. Clear stale saved values if the source is unset.
if [[ ${LD_LIBRARY_PATH+x} ]]; then
  export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
else
  unset CTLE_CADENCE_LD_LIBRARY_PATH
fi
if [[ ${LD_PRELOAD+x} ]]; then
  export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"
else
  unset CTLE_CADENCE_LD_PRELOAD
fi
export CTLE_PYTHON="${CTLE_PYTHON:-python3}"
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD "$CTLE_PYTHON" script/sd_ctle_stage4c.py "$@"
