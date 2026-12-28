#!/usr/bin/env bash
# Run from a trusted Cadence terminal. No persistent environment changes.
set -euo pipefail
lp_set=${LD_LIBRARY_PATH+x}
lp=${LD_LIBRARY_PATH-}
pre_set=${LD_PRELOAD+x}
pre=${LD_PRELOAD-}
unset LD_LIBRARY_PATH LD_PRELOAD
src=${BASH_SOURCE[0]}
case "$src" in
  */*) folder=${src%/*} ;;
  *) folder=. ;;
esac
cd -P -- "$folder"
worker="$PWD/ctle_vm.py"
[[ -f "$worker" && -r "$worker" ]] || { printf '%s\n' 'ctle_vm.py is missing or unreadable' >&2; exit 2; }
exec /usr/bin/python3 -I -c '
import os, runpy, sys
assert "LD_LIBRARY_PATH" not in os.environ and "LD_PRELOAD" not in os.environ
lp_set, lp, pre_set, pre, worker = sys.argv[1:6]
if lp_set:
    os.environ["LD_LIBRARY_PATH"] = lp
if pre_set:
    os.environ["LD_PRELOAD"] = pre
sys.argv = [worker, "serve"] + sys.argv[6:]
runpy.run_path(worker, run_name="__main__")
' "$lp_set" "$lp" "$pre_set" "$pre" "$worker" "$@"
