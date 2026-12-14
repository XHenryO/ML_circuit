# CTLE Stage 4A+B engineering validation v1.0.0

Place `ctle_dataset_loader.py` and `stage4ab_joint_validation.py` in the Inverse-main project root. Python 3.9+ with NumPy and pandas is recommended (use versions compatible with your Python). No SciPy, Cadence, or network access is required.

PowerShell:

```powershell
Set-Location 'D:\git_ML_circuit\Inverse-main'
python -m pip install numpy pandas
python stage4ab_joint_validation.py --project .
```

Default output is `dataset/analysis/stage4ab/validation/`. Existing nonempty output directories are never overwritten; use `--output dataset/analysis/stage4ab/validation_v02` to rerun. `--help` describes optional topology/stage filters and tolerances; do not filter the first full audit. Exit code 2 means FAIL findings, not necessarily program crash; inspect the report and upload zip. If there is a Python traceback before report generation, send it separately.

Upload `validation_upload.zip` only. It contains aggregated checks, issues, and reasonably small duplicate/invalid details. Full NPZ, CSV data, and dataset_index remain local. The audit is preliminary and is not a physical reliability or release qualification.

## Loader example

```python
from ctle_dataset_loader import load_dataset
blocks = load_dataset('.', stages='4AB', subset='all_ac',
    validation_index='dataset/analysis/stage4ab/validation/dataset_index.csv')
for block in blocks:
    mask = block.index['selected'].to_numpy() # AC valid irrespective of numeric OP flag
    ready = mask & block.index['ml_ready'].to_numpy() # only audited PASS / PASS_WITH_WARNINGS
    X_mag = block.magnitude_db[ready]
    X_phase = block.phase_deg[ready]
    Y = block.parameters[ready] # keep each topology's own parameter names and dimensions
    metadata = block.index.loc[ready].copy()
    print(block.source.topology, X_mag.shape, Y.shape, block.parameter_names)
```

`subset='numeric_op_pass'` selects recorded true/pass flags; historical reconstructed flags are excluded by default unless `allow_historical_reconstructed=True`. `stages='all'` includes history and formal, `stages='history'` includes Stage 3A, 3B, and pre4. Without an audit index, `ml_ready` is false; the loader is not an independent quality certification. Inspect `data_quality` and `issues.csv` before deciding whether any NOT_VERIFIED record can enter your analysis. No data are silently deleted. Mixed frequency grids raise an error rather than being resampled.

## Design choices and limits

- Historical paths come from `stage4a_joint_analysis.py` in the GitHub repository; formal files use `stage4a/` and `stage4b/` with the SD-CTLE 4A checkpoint fallback. The two representations are never double-counted. Stage 1/2 and test data are excluded.
- Formal NPZ schema from Stage 4A generation scripts is `sample_ids`, `H_real`, `H_imag`. Derived magnitude/phase are not independent reference arrays. Response metrics are used as an additional scalar check. Phase residuals use modulo 360 degrees. No sign correction.
- Exact float64 parameter keys and exact complex response keys are separate from 13-significant-digit grouping. All samples are retained. Strict numeric near-pair screening uses five necessary anchor conditions and full-grid comparison; broader engineering similarity is not measured here. Historical sweep source is a conservative lineage label, not a complete neighbor-aware split.
- Default tolerances: grid relative 1e-8 (existing repository convention), magnitude 1e-5 dB, phase 1e-4 degree, parameter relative 1e-12, strict numeric near response relative 1e-8 + absolute 1e-12. These are engineering comparison defaults for float64/CSV round trips, not physical specifications. Float32 or deliberately rounded data may require separate review. Phase uses circular error.
- Code and source hashes, configuration, plan, ID joins, batch summaries, stored metrics and OP flags are checked. Original batch arrays cannot be replayed if removed by cleanup. Configuration records and template declarations do not independently prove all per-sample netlists or true polarity; manual source/schematic review may still be required. The Stage 4B scripts were not in the GitHub script directory at review time; the local audit looks for them and recorded source hashes.
- The synthetic smoke test checks checkpoint discovery, ID joins, wrapped-phase comparison, duplicate groups, expected-count failure, and output creation. It is not a test on the real repository arrays. Optional: `python test_validation.py` from the folder containing all three scripts.
