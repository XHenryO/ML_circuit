#!/usr/bin/env bash
# Run from Inverse-main root. Both OCEAN processes must exit before cleanup.
set -euo pipefail
cd "$(dirname "$0")/.."
unset CTLE_MULTI_PATH_LHS_BATCH CTLE_REEXTRACT CTLE_LHS_SAMPLES CTLE_LHS_SEED CTLE_MULTI_PATH_OUTPUT
unset CTLE_PATH_STAGE4A_DRIVER_PID CTLE_PATH_STAGE4A_BATCH
export CTLE_PYTHON="${CTLE_PYTHON:-python3}"
helper=script/ctle_path_stage4a.py
stage_parent=dataset/setup/stage4/CTLE-Path
mkdir -p "$stage_parent"
exec 9>"$stage_parent/.stage4a.lock"
flock -n 9 || { echo 'Stage4A already running; refusing concurrent access.' >&2; exit 1; }
export CTLE_PATH_STAGE4A_DRIVER_PID=$$
py() { env -u LD_LIBRARY_PATH -u LD_PRELOAD "$CTLE_PYTHON" "$helper" "$@"; }
py guard
marker="$stage_parent/.stage4a.ocean.pid"
rm -f -- "$marker"
child=""
interrupt() {
  if [[ -n "$child" ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" || true
  fi
  exit 130
}
trap interrupt INT TERM HUP
for batch in batch_001 batch_002; do
  action=$(py action "$batch")
  case "$action" in
    finalized) break ;;
    cleaned) continue ;;
    run)
      export CTLE_PATH_STAGE4A_BATCH="$batch"
      # OCEAN exit is awaited. Nonzero exit leaves checkpoint and scratch for resume.
      ocean -nograph -restore script/ctle_path_stage4a.ocn &
      child=$!
      # Record Linux start time as well as PID (avoid stale PID reuse).
      if [[ -r /proc/$child/stat ]]; then
        start=$(sed 's/^.*) //' "/proc/$child/stat" | awk '{print $20}')
        if [[ -n "$start" ]]; then
          printf "%s %s\n" "$child" "$start" > "$marker.tmp"
          mv -f -- "$marker.tmp" "$marker"
        fi
      fi
      wait "$child"
      child=""
      py guard
      rm -f -- "$marker"
      py cleanup "$batch"
      ;;
    cleanup) py cleanup "$batch" ;;
    *) echo "Unknown stage action: $action" >&2; exit 1 ;;
  esac
done
py finalize
