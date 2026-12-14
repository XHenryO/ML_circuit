# CTLE Stage 4A+B engineering validation (automated preliminary report)

Overall: **FAIL**; formal only: **FAIL**.

| Topology | History AC | 4A AC | 4B AC | 4AB OP pass (AC subset) | 4AB status |
|---|---:|---:|---:|---:|---|
| SD-CTLE | 0 | 0 | 0 | 0 | FAIL |
| CTLE-IND | 0 | 0 | 0 | 0 | FAIL |
| CTLE-RC | 0 | 0 | 0 | 0 | FAIL |
| CTLE-Path | 0 | 0 | 0 | 0 | FAIL |

## Limitations
- Magnitude and phase are usually derived; no independent stored array implies no independent pointwise verification.
- Retained summary hashes and ID/metric checks are not an independent replay of Spectre.
- Strict numerical near duplicates are screened on five anchors and checked on the entire grid; broader approximate response redundancy, lineage-aware neighbor groups and ML splits are Step 2.
- Historic numeric OP flags are reconstructed, not assumed equivalent.
- Physical polarity and PDK reliability require source/schematic review.

## Issues
- FAIL: SD-CTLE 3A: expected exactly one historical NPZ; found 0
- FAIL: SD-CTLE 3B: expected exactly one historical NPZ; found 0
- FAIL: SD-CTLE pre4: expected exactly one historical NPZ; found 0
- FAIL: SD-CTLE 4A: missing merged NPZ; unexpected checkpoint count 0
- FAIL: SD-CTLE 4B: missing merged NPZ; unexpected checkpoint count 0
- FAIL: CTLE-IND 3A: expected exactly one historical NPZ; found 0
- FAIL: CTLE-IND 3B: expected exactly one historical NPZ; found 0
- FAIL: CTLE-IND 3B: expected exactly one historical NPZ; found 0
- FAIL: CTLE-IND 3B: expected exactly one historical NPZ; found 0
- FAIL: CTLE-IND pre4: expected exactly one historical NPZ; found 0
- FAIL: CTLE-IND 4A: missing merged NPZ; unexpected checkpoint count 0
- FAIL: CTLE-IND 4B: missing merged NPZ; unexpected checkpoint count 0
- FAIL: CTLE-RC 3A: expected exactly one historical NPZ; found 0
- FAIL: CTLE-RC 3B: expected exactly one historical NPZ; found 0
- FAIL: CTLE-RC pre4: expected exactly one historical NPZ; found 0
- FAIL: CTLE-RC 4A: missing merged NPZ; unexpected checkpoint count 0
- FAIL: CTLE-RC 4B: missing merged NPZ; unexpected checkpoint count 0
- FAIL: CTLE-Path 3A: expected exactly one historical NPZ; found 0
- FAIL: CTLE-Path 3B: expected exactly one historical NPZ; found 0
- FAIL: CTLE-Path pre4: expected exactly one historical NPZ; found 0
- FAIL: CTLE-Path 4A: missing merged NPZ; unexpected checkpoint count 0
- FAIL: CTLE-Path 4B: missing merged NPZ; unexpected checkpoint count 0
- NOT_VERIFIED: SD-CTLE history: historical AC count differs from expected 1007: 0
- NOT_VERIFIED: CTLE-IND history: historical AC count differs from expected 1165: 0
- NOT_VERIFIED: CTLE-RC history: historical AC count differs from expected 1144: 0
- NOT_VERIFIED: CTLE-Path history: historical AC count differs from expected 1388: 0
