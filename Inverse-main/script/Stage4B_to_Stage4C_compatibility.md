# CTLE-IND Stage 4B → Stage 4C compatibility

| Item | Stage 4B | Stage 4C |
| --- | --- | --- |
| Samples and batches | 4,000; eight batches of 500 | 4,500 development in nine batches; 500 blind in a separate batch |
| Candidate source | Stage 4B group LHS generated in Python | Preflight frozen manifests, exact SHA-256 and quota checks; no sampler |
| SI circuit variables | W, L, RL, Rs, CS, ibias, common IND | Same seven bindings and two physical `l=IND` inductors |
| Circuit model | Original `template.scs` and TT model section | Identical template SHA; model include hash checked |
| AC data | 1201 float64 frequencies; complex H split into float64 arrays | Same frequency grid and `sample_ids/H_real/H_imag` schema |
| CSV tables | `parameters`, `circuit_op`, `mos_op`, `validation`, `response_metrics`, `sampling_manifest` | Same file names; Stage 4B columns preserved. Manifest adds frozen/actual UID, replacement relation, attempt number and split. |
| Metrics and numeric OP | Stage 4B helper implementation | Same imported functions, including log-frequency dB interpolation and numeric OP gate |
| Batch handling | Eight committed checkpoints; eventual merge | Nine development checkpoints and one private blind checkpoint; each 500 accepted records |
| Technical failures | Retained diagnostics | Frozen same-group/same-split reserves; failed raw records retained in `_raw` and `attempts.json` |
| Manifest integrity | Stage 4B plan and file hashes | Full four-topology JSONL hash checked against global preflight report; filtered CTLE-IND rows re-serialized canonically and checked against IND group record and Stage 4C config |
| Cadence/Python library environment | Stage 4B helper restores Cadence loader variables | Linux launcher saves loader variables, starts Python with them unset, and uses the Stage 4B helper to restore them for Ocean/Spectre |
| Numeric OP fail | AC preserved with failure label | Same; no replacement if AC and required OP extraction are present |
| Isolation | One public dataset | Development in `CTLE-IND/stage4c`; blind and private reserve in Git-ignored `stage4c_preflight/private_blind` |

`summary.json` includes per-batch counts, technical failures, actual attempts and numeric OP pass counts. Stage 4A and 4B paths are read only. The new `sampling_manifest.csv` uses the **actual simulated UID** as `sample_id`; `frozen_uid` and `original_frozen_uid` retain the planned member. This preserves the NPZ/CSV ID join when a reserve is used. The `attempts.json` file records technical failures outside the accepted data tables.

Offline checks confirm the generated deck has explicit 0°/180° differential sources, common IND, the same RL/IND SI mapping, 40 fF output load, 27°C and the 100 kHz–100 GHz, 200-per-decade sweep. Only actual Cadence execution can validate Spectre parsing, PSF paths and real OP extraction.
