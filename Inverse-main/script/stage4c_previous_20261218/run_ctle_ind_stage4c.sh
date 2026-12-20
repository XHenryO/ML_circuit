#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-run}" in
  run|preflight|status|verify|finalize|cleanup) action="${1:-run}" ;;
  *) echo 'Usage: bash script/run_ctle_ind_stage4c.sh [run|preflight|status|verify|finalize|cleanup] [development|blind]' >&2; exit 2 ;;
esac
split="${2:-development}"
[[ "$split" == development || "$split" == blind ]] || exit 2
# Keep Cadence's libraries for Ocean/Spectre, but launch Python without them.
# ctle_ind_stage4b.cadence_env() restores these saved values for Cadence.
if [[ ${LD_LIBRARY_PATH+x} ]]; then
  export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
fi
if [[ ${LD_PRELOAD+x} ]]; then
  export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"
fi
unset LD_LIBRARY_PATH LD_PRELOAD
exec python3 script/ctle_ind_stage4c.py "$action" "$split"
