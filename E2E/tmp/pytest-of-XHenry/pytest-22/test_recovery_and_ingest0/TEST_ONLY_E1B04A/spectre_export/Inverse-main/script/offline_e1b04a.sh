#!/usr/bin/env bash
# Preserve Cadence's libraries in its children and keep Python/NumPy isolated.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
unset CTLE_NETLIST CTLE_PORTS_JSON CTLE_MULTI_PATH_OUTPUT CTLE_REEXTRACT
unset CTLE_MULTI_PATH_LHS_BATCH CTLE_LHS_SAMPLES CTLE_LHS_SEED
if [[ ${LD_LIBRARY_PATH+x} ]]; then export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"; fi
if [[ ${LD_PRELOAD+x} ]]; then export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"; fi
if (( $# )); then echo "This launcher takes no arguments" >&2; exit 2; fi
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD "${CTLE_PYTHON:-python3}" -B script/inverse_e1b04a.py offline
