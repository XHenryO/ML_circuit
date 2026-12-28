#!/usr/bin/env bash
set -euo pipefail
unset LD_LIBRARY_PATH LD_PRELOAD
exec /bin/bash "$HOME/.local/share/ctle-spectre/current/control.sh" uninstall
