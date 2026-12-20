#!/usr/bin/env bash
# Preserve Cadence's libraries in its children and keep Python/NumPy isolated.
set -euo pipefail
cd "$(dirname "$0")/.."
unset CTLE_NETLIST CTLE_PORTS_JSON CTLE_MULTI_PATH_OUTPUT CTLE_REEXTRACT
unset CTLE_CADENCE_LD_LIBRARY_PATH CTLE_CADENCE_LD_PRELOAD
if [[ ${LD_LIBRARY_PATH+x} ]]; then export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"; fi
if [[ ${LD_PRELOAD+x} ]]; then export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"; fi
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD "${CTLE_PYTHON:-python3}" -B script/ctle_path_stage4c.py "$@"
