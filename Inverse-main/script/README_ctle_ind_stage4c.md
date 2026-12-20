# CTLE-IND Stage 4C

Place `ctle_ind_stage4c.py`, `.ocn`, `_v01.json`, and `run_ctle_ind_stage4c.sh` in `Inverse-main/script/`. The already executed Stage 4B `ctle_ind_stage4b.py`, Stage 4B output (`template.scs`, `topology.json`, `config.json`) and frozen preflight directory must remain at their original paths. Use Linux with Python 3, NumPy, Git and Bash; Ocean, Spectre, the same licensed Cadence host and original PDK model path are required for `run`. No Stage 4B files are edited.

From the Linux terminal, change into `Inverse-main/`. First check all three original frozen manifests without invoking Cadence:

```bash
bash script/run_ctle_ind_stage4c.sh preflight development
```

Then start the development run:

```bash
bash script/run_ctle_ind_stage4c.sh run development
```

Run the same command to resume. After all nine development batches are committed, development `data/` is merged and verified. To run the independently frozen blind batch locally, after development:

```bash
bash script/run_ctle_ind_stage4c.sh run blind
```

Blind input/output/logs live under `dataset/setup/stage4/stage4c_preflight/private_blind/`; this directory **must be Git ignored**, with `private_blind/blind_manifest.jsonl`, `private_blind/reserve_manifest.jsonl` and the preexisting private seeds. The runner checks the SHA-256 of each **complete four-topology JSONL** against the global key in `preflight_results.json`; it then filters CTLE-IND, serializes rows with sorted keys, compact separators and UTF-8 (`ensure_ascii=False`), and checks each IND hash against the corresponding group record and local Stage 4C config. This is done in both `frozen()` and `plan()`. It never generates candidates. The blind run is a separate explicit command, and public development outputs do not contain blind data.

The shell launcher saves `LD_LIBRARY_PATH` and `LD_PRELOAD` as `CTLE_CADENCE_LD_LIBRARY_PATH` and `CTLE_CADENCE_LD_PRELOAD`, unsets the loader variables before starting Python, and restores the saved values when starting Ocean and Spectre. Do not call `python3 script/ctle_ind_stage4c.py run` directly from an unclean Cadence library environment.

Maintenance commands, with `development` or `blind` as the second argument:

```bash
bash script/run_ctle_ind_stage4c.sh status development
bash script/run_ctle_ind_stage4c.sh verify development
bash script/run_ctle_ind_stage4c.sh finalize development
bash script/run_ctle_ind_stage4c.sh cleanup development
```

`finalize` reads only checkpoints and cannot invoke a simulator. `cleanup` verifies artifacts and deliberately retains all raw decks, PSF, logs and checkpoints, including failed attempts. No unknown Cadence process is killed. An interrupted Spectre state without a conclusive execution marker stops for manual inspection, keeping raw files. A repeated run skips verified committed batches and continues unfinished slots.

Technical failures consume the next frozen same-group same-split reserve and leave the failed UID, deck and log under `_raw/`. AC-valid numeric OP failures are accepted with their label. When a reserve group is empty, processing stops. Each accepted `sampling_manifest.csv` row carries the original frozen UID, actual UID, replacement link, split and attempt number; `attempts.json` retains failed rows separately. The exact Stage 4B CSV/NPZ file set is preserved in `data/`, with additional manifest columns; existing Stage 4B columns are retained. `frequency.npy` is 1201 float64 points and `ac_response.npz` contains `sample_ids`, `H_real`, `H_imag` in the accepted row order. Response metric interpolation and numeric OP rules are called directly from the unchanged Stage 4B module.

`status` and the final summary record technical failures against the provisional 50-extra-attempt topology budget. Exceeding it raises a warning but does not change the frozen reserve order. The public development report contains no blind counters; the private blind report may include the aggregate.

The Stage 4C deck is rendered from the Stage 4B circuit fragment using its established SI mapping. `W`, `L`, `RL`, `Rs`, `CS`, `ibias`, and one common `IND` are inserted into a top-level `parameters` statement. Both `L0` and `L1` refer to `IND`. The source has 0°/180° differential excitation; the deck uses the same `acResp ac start=100k stop=100G dec=200`, 27°C, precision and 40 fF outputs. The original PDK model include SHA is checked before preparation.

## Offline checks and remaining Cadence gate

See `CTLE-IND_stage4c_offline_report.json` in the deliverable. A synthetic 18,000/2,000/1,536-line, four-topology-style fixture passes the two-level hash checks, 4,500-slot development `prepare`, 500-slot blind `prepare`, recovery plan verification, blind isolation and two different tampering rejection tests. The original private blind/reserve bytes were not supplied, so exact local frozen-input validation and a complete 500-sample batch remain **NOT_TESTED** here. The runner will reject missing or changed original files on the Linux machine. The exported Stage 4B template was rendered offline, but no Ocean, Spectre or PDK model is available in this workspace; real DC/AC, OP paths, OCN parsing and batch publication still require a Cadence run. Do not copy private files into a public repository or this deliverable.
