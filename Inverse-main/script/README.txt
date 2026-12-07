CTLE-Ind single-parameter sweep (v0.3.3 simulation core)

Copy ctle_ind_single.py, ctle_ind_single.ocn, ctle_ind_single_config.json,
and ctle_ind_v03.json into Inverse-main/script/. The last file is unchanged
from the v0.3.3 five-point batch; existing five-point scripts are not replaced.
Run from the project root:
  cd /mnt/hgfs/Inverse-main
  ocean -nograph -restore script/ctle_ind_single.ocn

Optional plan preview (no Cadence required, requires numpy):
  python3 script/ctle_ind_single.py plan

Output directories created automatically:
  dataset/setup/Ind/single_v03_*/CTLE_Work/
  dataset/setup/Ind/single_v03_*/CTLE_Dataset/

Default 7 points/parameter; W and L use the original legal geometry grid;
RL, Rs, CS, ibias and IND use log spacing. Existing six bounds unchanged.
One baseline is retained, and no two parameters change together.
IND was fixed at 1.8 nH in the previous configuration, with no confirmed bounds.
0.5--3.6 nH is a NEW provisional exploratory range, not an approved limit.
To preserve IND fixed instead, set inductance_exploratory_range_h to null
in ctle_ind_single_config.json (42 unique samples at 7 points instead of 49).
Change points_per_parameter to adjust the number of levels. The actual plan is
saved in CTLE_Work/sweep_plan.json; every subsequent stage uses that snapshot.

Simulation conditions, topology binding, netlist rendering, AC extraction,
OP checks and CSV/NPZ schema preserved from v0.3.3. The original ADE netlist
is read as-is; automatic schematic re-netlisting is NOT implemented. Ensure
it represents your current schematic before running.

Offline test: python3 test_single.py (from script folder). Tests use mock
Cadence executables, a minimal fixture netlist and synthetic extracted values;
these are not actual Spectre results. No Cadence/PDK execution performed here.
