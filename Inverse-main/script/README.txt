CTLE-Ind five-point pilot, fixed inductance (v0.3.3)

Replace both script/ctle_ind_five.py and script/ctle_ind_v03.json.
The OCEAN file is unchanged and supplied for convenience.
Run from the project root:
  cd /mnt/hgfs/Inverse-main
  ocean -nograph -restore script/ctle_ind_five.ocn
Output directories are created automatically under dataset/setup/Ind/.

Rules for this and future CTLE topology adapters:
1. Use the exact design() netlist path in the supplied OCEAN export. Never
   prefer another file merely because it exists; do not silently fall back.
2. Bind design variables by their actual circuit use, not their names.
   Unused variables do not take part in geometry validation or scanning.
   n=4 is not a finger count unless nr actually references n.
3. Check resolved actual MOS nr and multi, not unrelated variables. Keep
   nr=8 and multi=1 as the common dataset standard. Do not edit PDK geometry
   by replacing a literal in the netlist. If actual attributes disagree,
   report exact source path, device, expression and resolved values.
4. Determine ports from actual connectivity or explicit mapping, not fixed
   names of internal nets. Preserve the differential response definition.
5. Output directories are made by the script, not by manual setup commands.

The default source is /home/minlei/simulation/3-ctle-ind/spectre/schematic/netlist/netlist
as specified by the uploaded oceanScript.ocn. Optional CTLE_NETLIST overrides
remain available for deliberate use, but are not required for normal runs.
The successful batch topology.json records the selected source path and
actual nr/multi. The five Rs values, AC grid and OP extraction are unchanged.

Regression tests: run python3 test_preflight.py beside the supplied files.
Synthetic tests cover stale input.scs, missing design path, unused n=4 with
actual nr=8, renamed input nodes, all five rendered samples, actual nr=4,
and actual parameter aliases. Real Cadence execution is not verified here.

V0.3.2: When design() points to an ADE circuit fragment with no top-level
parameters statement, the renderer inserts declarations for mapped design
variables using the v0.3 configuration and the five sweep samples. Existing
declarations are updated in place; unrelated declarations and MOS geometry
are preserved. Source netlist remains unchanged. topology.json records
which declarations were present and which were added. Tests cover complete,
partial and absent declarations, tabs, comments and all five samples.

V0.3.3: IND is now bound to both actual load inductors and set to 1.8 nH
per side for every Rs point. The new ind_h column records the value in SI
units. Existing IND declarations are updated, missing declarations inserted.
Approximate ideal shunt-peaking baseline: (sqrt(2)-1)*RL**2*CL = 1.875 nH.
No automatic schematic netlist regeneration is added in this version.
Regression tests also exercise the actual load ordering and missing IND.
