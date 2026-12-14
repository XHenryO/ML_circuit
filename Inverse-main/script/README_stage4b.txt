SD-CTLE Stage 4B — exactly 4,000 new designs, 8 batches of 500
================================================================
INSTALL: Copy only sd_ctle_stage4b.py, sd_ctle_stage4b.ocn,
sd_ctle_stage4b_v01.json and run_sd_ctle_stage4b.sh into Inverse-main/script/.
Do not replace historical modules or data. Existing dependencies:
sd_ctle_five.py, sd_ctle_joint.py, sd_ctle_v03.json (actual Stage 4A versions).
Existing verified Stage 4 Test and Stage 3 data must remain available.
The Stage 4A reference may be either final data/ or both verified checkpoints.
The prepare() preflight compares current dependency SHA-256 with the hashes
in the actual Stage 4A sampling_plan.json. The script locks the full new plan,
records the source parameter CSV SHA-256, and reuses the plan on resume.

RUN from /mnt/hgfs/Inverse-main:
    bash script/run_sd_ctle_stage4b.sh
Same command resumes after an interruption. No environment variable needed.
    bash script/run_sd_ctle_stage4b.sh plan
    bash script/run_sd_ctle_stage4b.sh status
    bash script/run_sd_ctle_stage4b.sh cleanup
    bash script/run_sd_ctle_stage4b.sh finalize
    bash script/run_sd_ctle_stage4b.sh verify
plan prints plan without launching Cadence; uses actual historical parameters.
finalize reads/verifies eight committed checkpoints and publishes data/ and
summary.json without starting any new simulation or deleting raw data.
cleanup verifies publication before deleting any raw files/checkpoints.
verify checks final metadata/data hashes, all 4,000 IDs and eight batch counts.
Do not launch internal OCN directly. The launcher isolates Python from Cadence
LD_LIBRARY_PATH and LD_PRELOAD, restoring saved libraries in Cadence children.
Output: dataset/setup/stage4/SD-CTLE/stage4b/ (not stage4a or test).

PROCESS SAFETY AND FINAL PUBLICATION
Stage 4A actual GitHub script required cleanup_batch() for every batch before
merge(); process guard could raise on a live Cadence child. Both Stage 4A
500-design checkpoints exist (AC valid 500+500; numeric OP 388+384) but both
cleanup_status=pending, and there is no final data/ or summary.json in the
GitHub root. A stale _ocean_active.json also exists. This proves checkpoint
publication succeeded but final publication did not occur. The exact process
that caused the last interruption cannot be established from the snapshot.
Stage 4B keeps the original _work_tmp/ shared-filesystem layout and original
OCEAN extractor. Each batch commits validated data before OCEAN exits; the
outer Python waits for OCEAN and checks the dedicated session and Spectre
markers before cleanup. The guard polls for up to 120 s, with boot identity
and start ticks, rather than aborting immediately on a transient child.
If a real process remains, it still refuses to delete raw files. This is a
safety feature; it does not kill unknown Cadence processes.
After all eight checkpoints commit, final publication is independent of raw
cleanup (read-only checkpoint merge). Even if the last session is still active,
finalize can publish verified scientific data under the outer file lock;
cleanup will remain pending until the process is gone. Before deleting any
checkpoint, final data is reopened and checked; raw cleanup must have completed.
A persistent marker allows resumption if checkpoint deletion was interrupted.
No automatic rerun of committed samples. No automatic history modifications.
If pending, use the same run command or cleanup after process exit; use finalize
if all eight checkpoints committed but no final summary exists. Do not manually
remove process markers or kill an unidentified process.

HISTORICAL DUPLICATE AUDIT
GitHub actual CSVs read: Stage3A 500, Stage3B 445, RL x Cs supplement 62,
Stage4A checkpoint 001 500, checkpoint 002 500. Total 2,007 historical rows.
Independent MT19937/LHS reconstruction (first normalized vector confirmed
against NumPy RandomState) compared all 4,000 candidate keys with those CSVs,
using canonical W/L ticks and 12 significant digits for the continuous SI
parameters. No matches. Runtime performs its own source read/verification,
using canonical W/L ticks and 15 significant digits, and stores the audit in
sampling_plan.json. A whole group's LHS is regenerated if a collision occurs;
no dynamic replacements based on performance. Source hashes and actual
seeds are recorded. 420101..420105 initially; batch shuffle 420191..420198.
The long-channel group uses Ibias 100–700 uA, exploratory=true.

ACTUAL SOURCE PROVENANCE (GitHub XHenryO/ML_circuit, Inverse-main/script)
Stage4A source SHA256 matches the locked Stage4A sampling_plan exactly:
  sd_ctle_stage4a.py 1d95a0f286ae87b3138fd0cdd488231a2313a9ab6a465b3555294e76f5bd8396
  sd_ctle_stage4a.ocn 82c54841ad5c8caa96d9dff6ec4ad3627d46e8636539ac344fae878fee791442
  sd_ctle_stage4a_v01.json 2193dd36908a661562174067d220555b8e6b513b38b39b01579796ab9e15f1ad
  run_sd_ctle_stage4a.sh 5a0031323f4a3bbb0c19f9e662040e5e637055672d5a15cc5f05cead2cf187fa
Required existing dependency hashes from that locked plan:
  sd_ctle_five.py 719e43b6d872bebb06945e822258ce7f7fd926de47d8f7bf03c59cf614db95e8
  sd_ctle_joint.py eb6f418ffdb274edf75bd655f73963bd80ebb01503d649ef9f0312e62645e626
  sd_ctle_v03.json 540e802cd71a5993efc09bdd51f160af61fec2d82165425fb967c90364746061
Template SHA256 from both Stage4 Test and Stage4A:
  6bc994ca882677eb74177aa6b1ed574e1dee15de6f239c310ddebe675355b0c5

OFFLINE TESTS
See offline_test_log.txt and offline_test_stage4b.py. Test driver uses a
TemporaryDirectory independent of the project output and never invokes Cadence.
It uses 4,000 synthetic plan records/complex responses; verifies 8 checkpoint
commits, final data rename interrupted before summary, idempotent merge,
partial checkpoint deletion ENOTEMPTY recovery, raw/diagnostic retention,
CSV/NPZ ID coverage, final counts, LF newline and hash corruption detection.
4,000 records, 3,996 mock AC responses, 3,784 mock numeric OP passes, 6 mock
failures. These are engineering-test numbers, NOT SD-CTLE scientific results.
The isolated test used the archived core module for basic grid, CSV schemas,
and SHA functions; the archived sd_ctle_five.py differs from the actual
GitHub runtime core. The LHS module and base JSON match the actual runtime
hashes. No simulation, actual netlist rendering, OCEAN execution, or real
HGFS cleanup was tested. The actual dependency hash preflight was added after
the full merge test; syntax and plan were rechecked after that addition.
To rerun the optional synthetic test after installation, copy the test driver
into script/ and invoke it with system Python and NumPy (Python 3.8+ for the
AST feature_version assertion), e.g. env -u LD_LIBRARY_PATH -u LD_PRELOAD
python3 script/offline_test_stage4b.py on a suitable offline Python environment.
The production code itself passes Python 3.6 grammar checks; a real CentOS 7
Cadence run is still needed. Never treat the mock data as formal Stage4B data.
