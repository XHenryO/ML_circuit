#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONPATH PYTHONHOME
umask 077
cd -P -- "$HOME/.local/share/ctle-spectre/current"
exec /usr/bin/python3 -I -B "$PWD/manage.py" "$@"
