from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *
from model import nmos_params, pmos_params  # Import MOSFET parameters from model module
circuit = Circuit('High-Gain Telescopic Cascode Single-Stage Amplifier')
# Define MOSFET models
circuit.model('nmos_model', 'nmos', **nmos_params)
circuit.model('pmos_model', 'pmos', **pmos_params)
# Power Supplies & DC Biasing (Vth = 0.22V, Vdd = 1.2V)
circuit.V('dd', 'Vdd', circuit.gnd, 1.2)
# Input Bias: Vin = Vth + Vov = 0.22V + 0.20V = 0.42V
circuit.V('in', 'Vin', circuit.gnd, 0.42)
# NMOS Cascode Gate Bias: Vbias1 = V_N1 + Vth + Vov = 0.20V + 0.22V + 0.20V = 0.62V
circuit.V('bias1', 'Vbias1', circuit.gnd, 0.62)
# PMOS Cascode Gate Bias: Vbias2 = V_N2 - |Vth| - Vov = 1.00V - 0.22V - 0.20V = 0.58V
circuit.V('bias2', 'Vbias2', circuit.gnd, 0.58)
# PMOS Main Load Gate Bias: Vbias3 = Vdd - |Vth| - Vov = 1.20V - 0.22V - 0.20V = 0.78V
circuit.V('bias3', 'Vbias3', circuit.gnd, 0.78)
# NMOS Transistors (Driver M1 & Cascode M2)
# MOSFET parameters: name, drain, gate, source, bulk, model, w, l
circuit.MOSFET('1', 'N1', 'Vin', circuit.gnd, circuit.gnd, model='nmos_model', w=5e-6, l=0.045e-6)
circuit.MOSFET('2', 'Vout', 'Vbias1', 'N1', 'N1', model='nmos_model', w=5e-6, l=0.045e-6)
# PMOS Transistors (Cascode Load M3 & Current Source Load M4)
circuit.MOSFET('3', 'Vout', 'Vbias2', 'N2', 'N2', model='pmos_model', w=10e-6, l=0.045e-6)
circuit.MOSFET('4', 'N2', 'Vbias3', 'Vdd', 'Vdd', model='pmos_model', w=10e-6, l=0.045e-6)
# High-impedance output stabilization load resistor for SPICE DC convergence
circuit.R('L', 'Vout', circuit.gnd, 1@u_MΩ)
# Analysis Part
simulator = circuit.simulator()

try:
    analysis = simulator.operating_point()
    fopen = open("gemini-3.6-flash_no_vlm/p51/0/p51_0_2_op.txt", "w")
    for node in analysis.nodes.values(): 
        fopen.write(f"{str(node)}\t{float(analysis[str(node)][0]):.6f}\n")
    fopen.close()
except Exception as e:
    print("Analysis failed due to an error:")
    print(str(e))
