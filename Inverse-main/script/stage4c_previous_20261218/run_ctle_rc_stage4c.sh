#!/usr/bin/env bash
# Linux entry point; preserve Cadence libraries for the Ocean/Spectre children.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
if [[ $# -eq 0 ]]; then
    set -- run
fi
if [[ -n "${LD_LIBRARY_PATH-}" ]]; then
    export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
fi
if [[ -n "${LD_PRELOAD-}" ]]; then
    export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"
fi
unset LD_LIBRARY_PATH LD_PRELOAD
exec python3 script/ctle_rc_stage4c.py "$@"
