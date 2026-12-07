CTLE-Ind five-point pilot (v0.3)

Copy all three ctle_ind_* files into Inverse-main/script/.
From Inverse-main (Cadence environment, Python 3 + NumPy):

  mkdir -p dataset/setup/Ind
  unset CTLE_IND_BATCH CTLE_REEXTRACT
  ocean -nograph -restore script/ctle_ind_five.ocn 2>&1 | tee "dataset/setup/Ind/ocean_$(date +%Y%m%d_%H%M%S).log"

The helper reads the ADE-generated input.scs (or netlist) under:
  /home/minlei/simulation/3-ctle-ind/spectre/schematic/netlist/
The OCEAN export supplied by the user contains variable assignments, not the
actual circuit connectivity. Re-export the physical PCell at nr=8, multi=1
before running; do not change only the scalar nr in an old netlist.

The script sweeps Rs only: 100, 200, 298.1012658, 500, 800 ohm.
The other six design-variable settings follow the SD pilot baseline and the
supplied OCEAN export, with W rounded to 1.61 um. L=30 nm (MOS channel length),
RL=336.4102564 ohm, CS=74.30379747 fF, Ibias=1 mA per branch.
The ADE parameter n is not modified, and its usage is recorded in topology.json.
If MOS nr references n, the exported value must already be 8.
Vdd=0.9 V; Vin=0.5 V DC per side; Vdc=0.5 V AC per side, 0/180 degrees;
CL=40 fF per side; top_tt, 27 C; 100 kHz to 100 GHz, 200 pts/decade.

Input nodes are discovered from the Vin sources and named ports or explicit
AC phases. The output ports are determined from CL and explicit port names
or directly connected same-side drains. If polarity is ambiguous, specify
actual names (do not use placeholder names):
  export CTLE_PORTS_JSON=/absolute/path/to/ports.json
Example JSON for standard external ports:
  {"in_p":"inp","in_n":"inn","out_p":"outp","out_n":"outn","vdd":"vdd","ground":"0"}
Optional netlist override: export CTLE_NETLIST=/absolute/path/to/input.scs
Optional output override: export CTLE_IND_OUTPUT=/absolute/path/to/setup/Ind

Each new run creates a separate smoke5_v03_* folder under dataset/setup/Ind.
  CTLE_Work/02_CTLE_IND/IND_000001 ... IND_000005: raw PSF, logs, input.scs,
  parameters.json, execution.json, dc.tsv, ac.tsv and extraction.log.
  CTLE_Dataset/config.json, frequency.npy and 02_CTLE_IND/{topology.json,
  template.scs, parameters.csv, circuit_op.csv, mos_op.csv, validation.csv,
  ac_response.npz}.
AC data are retained independently of OP constraints; missing/non-finite or
wrong-grid AC is not retained. Region mapping is unknown, saturation margin is
recorded for review, no saturation/region gate for pilot data retention.
The conservative final_valid flag remains false until engineering criteria
and local OP mappings can be verified; use ac_data_pass for AC samples.

This is a two-RF-NMOS, two-independent-current-sink, differential CTLE adapter.
RL need not be directly between Vdd and output, allowing series inductors.
If actual circuit differs in topology or parameter bindings, preflight stops
rather than fabricating a mapping. Python mock tests passed (including renamed
input nodes, series inductors, 5 rendered samples, 4 valid synthetic AC plus one
missing AC, and data-set output). No real Cadence/Spectre test performed here.
A fresh batch is used per run; automatic failed-sample retry is not implemented.
