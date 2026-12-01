from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *
from model import nmos_params, pmos_params
# Create the circuit container
circuit = Circuit('High-Gain Telescopic Cascode Single-Stage Amplifier')
# 1. Define MOSFET Models
circuit.model('nmos_model', 'nmos', **nmos_params)
circuit.model('pmos_model', 'pmos', **pmos_params)
# 2. Define DC Voltage Supplies & Biasing
# Vdd = 1.2V supply
circuit.V('dd', 'Vdd', circuit.gnd, 1.2)
# Vin = Vth + Vov = 0.22V + 0.2V = 0.42V
circuit.V('in', 'Vin', circuit.gnd, 0.42)
# Vbias1 for NMOS Cascode (M2): V_N1 + Vth + Vov = 0.25V + 0.22V + 0.2V = 0.67V
circuit.V('bias1', 'Vbias1', circuit.gnd, 0.67)
# Vbias2 for PMOS Cascode (M3): Vdd - V_N2_drop - |Vth| - Vov = 1.2V - 0.25V - 0.22V - 0.2V = 0.53V
circuit.V('bias2', 'Vbias2', circuit.gnd, 0.53)
# Vbias3 for PMOS Load (M4): Vdd - |Vth| - Vov = 1.2V - 0.22V - 0.2V = 0.78V
circuit.V('bias3', 'Vbias3', circuit.gnd, 0.78)
# 3. Transistor Connections (Format: Name, Drain, Gate, Source, Bulk, Model, W, L)
# M1: NMOS Input Driver Stage (Bulk tied to Source: gnd)
circuit.MOSFET('1', 'N1', 'Vin', circuit.gnd, circuit.gnd, model='nmos_model', w=5e-6, l=0.045e-6)
# M2: NMOS Cascode Stage (Bulk tied to Source: N1)
circuit.MOSFET('2', 'Vout', 'Vbias1', 'N1', 'N1', model='nmos_model', w=5e-6, l=0.045e-6)
# M3: PMOS Cascode Active Load (Bulk tied to Source: N2)
circuit.MOSFET('3', 'Vout', 'Vbias2', 'N2', 'N2', model='pmos_model', w=10e-6, l=0.045e-6)
# M4: PMOS Current Source Load (Bulk tied to Source: Vdd)
circuit.MOSFET('4', 'N2', 'Vbias3', 'Vdd', 'Vdd', model='pmos_model', w=10e-6, l=0.045e-6)
# Analysis Setup
simulator = circuit.simulator()

try:
    analysis = simulator.operating_point()
    fopen = open("gemini-3.6-flash_no_vlm/p51/0/p51_0_1_op.txt", "w")
    for node in analysis.nodes.values(): 
        fopen.write(f"{str(node)}\t{float(analysis[str(node)][0]):.6f}\n")
    fopen.close()
except Exception as e:
    print("Analysis failed due to an error:")
    print(str(e))
