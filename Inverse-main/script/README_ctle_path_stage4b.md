# CTLE-Path Stage 4B v01

Install the four new `ctle_path_stage4b*` files in the existing `Inverse-main/script/` directory. Keep the already validated `ctle_multi_path_lhs.py` and `ctle_multi_path_v03.json` unchanged. No new Python packages beyond the original NumPy dependency. Requires the original Cadence/OCEAN/Spectre environment and ADE netlist, CentOS 7-compatible shell and Python >=3.6.

## Launch and resume

```bash
cd /mnt/hgfs/Inverse-main
export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"
export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"
env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_path_stage4b.py run
```

The `run` command restores the saved Cadence environment for the shell driver, which launches each independent OCEAN process. OCEAN runs the Python helper with the two library variables removed; the unchanged helper restores them for Spectre. The driver waits for OCEAN to exit before cleanup. Repeat the same command to resume. Do not launch the OCN directly.

After the above `export` commands, use the following safe administration commands (no Spectre simulation is started by these commands):

```bash
# optional: persist and validate the full plan before starting OCEAN
 env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_path_stage4b.py initialize
# read-only status
 env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_path_stage4b.py status
# independent cleanup; change batch_003 to the relevant batch_001..batch_008
 env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_path_stage4b.py cleanup batch_003
# final merge / cleanup recovery, after all eight batches are committed and cleaned
 env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_path_stage4b.py finalize
# final verification
 env -u LD_LIBRARY_PATH -u LD_PRELOAD python3 script/ctle_path_stage4b.py verify
```

`plan` prints a freshly computed plan without persisting or simulating; `initialize` persists and validates it under the stage lock. Existing plans are not regenerated on resume. The configuration JSON is the single source of Stage 4B sampling settings; the original v0.3 JSON remains the only circuit simulation configuration. The plan embeds the sampling JSON and its SHA-256, and records history file hashes, row counts, and any within-stratum duplicate repairs.

## Historical files required at runtime

`stage4a/data/parameters.csv` (1000+ rows), old `Multi-path/lhs_v03_*/CTLE_Dataset/03_CTLE_MULTI_PATH/parameters.csv` (500+), `Multi-path/followup/**/CTLE_Dataset/03_CTLE_MULTI_PATH/parameters.csv` (788+), and `Multi-path/pre_stage4_highfreq/**/CTLE_Dataset/03_CTLE_MULTI_PATH/parameters.csv` (100+), all relative to `dataset/setup/` (Stage 4A is under `stage4/CTLE-Path/`). All 11 SI columns must exist. Any missing or incomplete history fails closed. Stage 4A `config.json`, `topology.json`, `template.scs`, `mapping.il` must also remain available for preflight reference verification. The source netlist must match the Stage 4A template on non-comment lines, and the mappings/model hashes must match. A change to the source deck, PDK, or historical files is not silently accepted.

Geometry is canonicalized by legal 10 nm / 1 nm grid ticks, and other SI values by 15 significant decimal digits, to tolerate serialization-only differences. If a complete 11-value tuple repeats, resample within its original LHS strata, up to 256 attempts before aborting. No response- or OP-based replacement. The 8 batches are 500 rows each, from five independently generated full-group LHS designs. Stage4A, Test and historical Multi-path outputs are not modified.

Final output: `dataset/setup/stage4/CTLE-Path/stage4b/`. The intermediate `_checkpoints/` retains per-sample records and batch read-back snapshots until final verified publication. `_work_tmp/` raw simulation data is cleaned per batch only after OCEAN exits; diagnostics are retained as needed. CSV uses UTF-8 and LF, with numeric_op_pass status pass/fail/unknown as in CTLE-Path Stage 4A. The original OP/reliability fields and shared-bias N/A are preserved.

## Offline verification performed

- Compared repository Stage 4A Python/OCN/Shell and unchanged helper/config with the previously delivered local versions (full-content lengths and checksum matched). OCEAN extraction procedure prefix exactly unchanged.
- Python 3.6 grammar and Bash syntax checked; actual Python 3.6 interpreter and Cadence not available here.
- Generated 4000 plan rows, checked all 11 dimensions, strata, exact batch quotas, deterministic reproducibility, and forced historical-duplicate repair. Regenerated Stage 4A plan plus synthetic Stage 3 fixture CSVs were used in the container. Actual historical CSV locations/headers were confirmed through GitHub; real cross-history overlap is enforced locally at initialize/prepare, not claimed to be verified here.
- Original helper render and collector tested with synthetic AC/DC TSV: 11 parameter mapping, complex polarity, M2/M3/M6/M7, shared I14 current, empty i_ibiass2_a, numeric OP pass with region unknown; environment restoration checked.
- 4000 synthetic sample checkpoints, eight batch payload publications/validations, skip of committed samples, simulated ENOTEMPTY cleanup failure and recovery, and final merge/re-open/hash checks passed. The test process reached its time limit after batch 5 commit; resumed from the saved fixture without recreating the first five batches. Final 4000 manifest/parameter rows, 16000 MOS rows, 3959 AC rows (41 synthetic failures), LF CSV, final cleanup, repeated finalize, and corrupt final-data detection passed. These are synthetic engineering-test results only, not simulated CTLE performance.
- No real Spectre simulations were started. Real OCEAN IPC, license, ADE/PDK preflight, and VMware filesystem behavior must be validated on the target VM.
