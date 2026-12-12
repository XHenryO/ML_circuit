SD-CTLE Stage 4A v01 -- 1000 designs, two 500-design execution batches
==================================================================
Install the four script/config files in Inverse-main/script/. Keep the
successful sd_ctle_five.py, sd_ctle_joint.py, sd_ctle_v03.json and all
historical/Test data unchanged. Do NOT replace those dependencies.

From /mnt/hgfs/Inverse-main:
  bash script/run_sd_ctle_stage4a.sh
This one command automatically creates or resumes the exact Stage 4A plan.
It starts OCEAN/Spectre separately for each batch, commits the checkpoint,
waits for OCEAN to EXIT, then performs independent Python cleanup before
starting the second batch. Do not launch the internal .ocn directly.

Optional commands (no new simulation):
  bash script/run_sd_ctle_stage4a.sh plan       # print plan only
  bash script/run_sd_ctle_stage4a.sh status     # read current state
  bash script/run_sd_ctle_stage4a.sh cleanup    # committed batches only
  bash script/run_sd_ctle_stage4a.sh verify     # final data verification
To resume use exactly the same default launch command. No RESUME variable,
external flock or manual deletion. If cleanup fails, repeat the launcher
or use cleanup; committed samples are never resimulated.

Output: dataset/setup/stage4/SD-CTLE/stage4a/
The working PSF files remain in _work_tmp, as in the aligned Stage 4 Test
framework; _checkpoints stores temporary committed batch data. Both are
removed only after verification, retaining diagnostics where necessary.
Final data contains exactly the eight requested files. Do not edit output
or scripts/config while a stage is in progress. Source/model hashes and
checkpoint data hashes are checked before reuse. Stage 4 Test data and
historical data are read-only preflight references. If the PDK, mapping,
config, prior verified Test outputs, or code have changed, preflight stops.

Seeds: stage=4101; group=410101,410102,410103,410104; shuffle=410191,410192.
Each group is generated as a full strict LHS then divided in half and the
batches shuffled independently. No adaptive replacement after simulation.
CSV numeric_op_pass is a boolean (true/false); region/DC validity retains
pass/fail/unknown. Run status and raw Spectre status remain categorical.

Offline verification performed with a mock scientific collector and 1000
synthetic records outside the project (no Cadence runs). Checks: full LHS,
quota/uniqueness, checkpoint commit, skip committed batch, failure/diagnostic
retention, failed cleanup recovery, active PID cleanup refusal, final merge
interrupted before summary, hash corruption detection, zero response,
CSV/NPZ IDs and shape. Python 3.6 grammar checked, Bash syntax checked,
OCEAN extraction procedures byte-for-byte equal to aligned Stage 4 Test.
Actual Cadence/PDK/HGFS execution remains unverified in this environment.
Directory rename is on the same filesystem; file fsync is mandatory.
Directory fsync is attempted; HGFS may not support it. These checks are not
an absolute guarantee against host power-loss or shared filesystem faults.
