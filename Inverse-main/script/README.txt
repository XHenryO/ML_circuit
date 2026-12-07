CTLE-Ind Stage 3 — joint Latin Hypercube Sampling (v0.3)

Install: extract into Inverse-main/script/. The included ctle_ind_v03.json
is byte-identical to the verified Stage 2 configuration; no need to change
or replace it if already present. No additional dependencies beyond NumPy.

Run from the existing Linux project root:
  cd /mnt/hgfs/Inverse-main
  ocean -nograph -restore script/ctle_ind_stage3.ocn

Optional plan-only inspection (does not require Cadence or a PDK):
  python3 script/ctle_ind_stage3.py plan
Optional offline regression tests:
  cd script
  python3 -m unittest -v test_stage3

Configuration: ctle_ind_stage3_config.json
  sample_count=500 (planned unique combinations, not successful count)
  seed=42 (NumPy RandomState MT19937); all seven design variables sampled.
  mapping: each variable independently linear or log.
  baseline: recorded, not injected as an extra sample.
  W/L: linear, nearest legal grid, 10 nm / 1 nm respectively.
  RL/Rs/CS/Ibias/IND: log. Bounds unchanged from Stage 2.
  IND range 0.5–3.6 nH remains exploratory, not PDK qualified.
  A full initial LHS is generated on [0,1)^7; mapped duplicate tuples are
  discarded and refilled in independent LHS blocks. Rounding/refill may
  alter exact strata coverage in the physical space. No OP/AC filtering.
  Default seed and 500 samples: 0 duplicate tuples, no refill required.

Output auto-created: dataset/setup/Ind/stage3_lhs_v03_<unique>/
  CTLE_Work/sweep_plan.json: actual parameters, normalized coordinates,
    seed, mapping policies, duplicate/replenishment records.
  CTLE_Work/scan_config.json: exact sampling configuration snapshot.
  CTLE_Work/02_CTLE_IND/IND_000001/...: netlists, PSF, logs and raw extraction.
  CTLE_Dataset/config.json, frequency.npy
  CTLE_Dataset/02_CTLE_IND/: same seven standard files as Stage 2.
  All attempted samples retained in CSV; valid AC retained in NPZ even if
  DC OP checks fail. No simulation retry to achieve a success quota.
  IDs are local to each batch (as in Stage 2); use batch ID + sample_id
  when combining Stage 1/2/3 or repeated runs to prevent ID collisions.

The script uses the same ADE netlist path, model and preparation as Stage 2.
It does NOT regenerate schematic netlists. Use the verified existing
8-finger, multi=1 netlist; if schematic changes, regenerate it in ADE first.
No changes to prepare_netlist, render, simulate, extract_ac, collect, or
OCEAN extraction routines. The inherited validation and warning policies
remain unchanged; region mapping, ideal inductors, SOA/body layout and
combined W/L PDK legality are not newly certified by this script.
The inherited exit code is nonzero if any AC sample fails or run is not
completed; the batch is still published with valid AC and failure records.

Offline tests: default 500-sample LHS, reproducibility, grid/range checks,
forced duplicate refill, 500 mock netlist preparations, and synthetic
20-sample CSV/NPZ aggregation with 19 valid AC and one failed simulation.
No actual Spectre or OCEAN run was performed in the development environment.
Verified Stage 2 GitHub source blob hashes:
  ctle_ind_single.py: 94d93b955debd1e836899e0298473159295f0a91
  ctle_ind_single.ocn: 95c7db8aed84130622ab37338025159e3860936d
  ctle_ind_v03.json: eeab0e3e8d7af1237b88f22a529cac4850c15279
