#!/usr/bin/env bash
set -euo pipefail
umask 077
export CTLE_HAS_LD_LIBRARY_PATH="${LD_LIBRARY_PATH+x}" CTLE_SAVE_LD_LIBRARY_PATH="${LD_LIBRARY_PATH-}"
export CTLE_HAS_LD_PRELOAD="${LD_PRELOAD+x}" CTLE_SAVE_LD_PRELOAD="${LD_PRELOAD-}"
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH PYTHONHOME
[[ $EUID -ne 0 ]] || { echo 'Use your normal Cadence login, not root.' >&2; exit 2; }
[[ -x /usr/bin/python3 ]] || { echo 'Missing /usr/bin/python3' >&2; exit 2; }
dir=${BASH_SOURCE[0]%/*}
[[ "$dir" != "${BASH_SOURCE[0]}" ]] || dir=.
cd -P -- "$dir"
printf '%s  %s\n' '3c439225fadabfaeb25f52b562c5dc5143f5d1ef5ec03dad03e1683a47cf942f' deploy.py 'be0183482b9a8d2d9109e1c72d2b1abbebb157302120abb423219d06dadfa9fc' ../configs/release.json | /usr/bin/sha256sum -c -
exec /usr/bin/python3 -I -B "$PWD/deploy.py" "$@"
