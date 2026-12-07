from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *
from model import nmos_params, pmos_params
circuit = Circuit('Single-Stage Folded Cascode Opamp')
# Define MOSFET models
circuit.model('nmos_model', 'nmos', **nmos_params)
circuit.model('pmos_model', 'pmos', **pmos_params)
# Power Supply and Input DC Common-Mode Voltage
circuit.V('dd', 'Vdd', circuit.gnd, 1.2)
circuit.V('inp', 'Vinp', circuit.gnd, 0.70)
circuit.V('inn', 'Vinn', circuit.gnd, 0.70)
# Optimized DC Bias Sources ensuring saturation of all devices
circuit.V('bias1', 'Vbias1', circuit.gnd, 0.85)  # PMOS Tail bias
circuit.V('bias2', 'Vbias2', circuit.gnd, 0.40)  # NMOS Current Sink bias
circuit.V('bias3', 'Vbias3', circuit.gnd, 0.59)  # NMOS Cascode bias
circuit.V('bias4', 'Vbias4', circuit.gnd, 0.61)  # PMOS Cascode bias
# 1. Tail Current Source (PMOS)
# MOSFET syntax: name, drain, gate, source, bulk, model, w, l
circuit.MOSFET('0', 'N_tail', 'Vbias1', 'Vdd', 'Vdd', model='pmos_model', w=10e-6, l=0.045e-6)
# 2. Differential Input Pair (PMOS)
circuit.MOSFET('1', 'N_fold1', 'Vinp', 'N_tail', 'N_tail', model='pmos_model', w=10e-6, l=0.045e-6)
circuit.MOSFET('2', 'N_fold2', 'Vinn', 'N_tail', 'N_tail', model='pmos_model', w=10e-6, l=0.045e-6)
# 3. NMOS Current Sinks
circuit.MOSFET('3', 'N_fold1', 'Vbias2', circuit.gnd, circuit.gnd, model='nmos_model', w=5e-6, l=0.045e-6)
circuit.MOSFET('4', 'N_fold2', 'Vbias2', circuit.gnd, circuit.gnd, model='nmos_model', w=5e-6, l=0.045e-6)
# 4. NMOS Cascode Transistors
circuit.MOSFET('5', 'N_cas_n1', 'Vbias3', 'N_fold1', 'N_fold1', model='nmos_model', w=5e-6, l=0.045e-6)
circuit.MOSFET('6', 'Vout', 'Vbias3', 'N_fold2', 'N_fold2', model='nmos_model', w=5e-6, l=0.045e-6)
# 5. PMOS Active Current Mirror Load
circuit.MOSFET('7', 'N_cas_p1', 'N_cas_n1', 'Vdd', 'Vdd', model='pmos_model', w=5e-6, l=0.045e-6)
circuit.MOSFET('8', 'N_cas_p2', 'N_cas_n1', 'Vdd', 'Vdd', model='pmos_model', w=5e-6, l=0.045e-6)
# 6. PMOS Cascode Transistors
circuit.MOSFET('9', 'N_cas_n1', 'Vbias4', 'N_cas_p1', 'N_cas_p1', model='pmos_model', w=10e-6, l=0.045e-6)
circuit.MOSFET('10', 'Vout', 'Vbias4', 'N_cas_p2', 'N_cas_p2', model='pmos_model', w=10e-6, l=0.045e-6)
# Circuit Simulator
simulator = circuit.simulator()

try:
    analysis = simulator.operating_point()
    fopen = open("gemini-3.6-flash_no_vlm/p52/0/p52_0_2_op.txt", "w")
    for node in analysis.nodes.values(): 
        fopen.write(f"{str(node)}\t{float(analysis[str(node)][0]):.6f}\n")
    fopen.close()
except Exception as e:
    print("Analysis failed due to an error:")
    print(str(e))
