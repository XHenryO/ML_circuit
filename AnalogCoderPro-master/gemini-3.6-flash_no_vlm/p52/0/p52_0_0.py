from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *
from model import nmos_params, pmos_params
circuit = Circuit('Telescopic Cascode Opamp')
# MOSFET Models
circuit.model('nmos_model', 'nmos', **nmos_params)
circuit.model('pmos_model', 'pmos', **pmos_params)
# Power Supplies and Bias Voltage Sources
circuit.V('dd', 'Vdd', circuit.gnd, 1.2)
circuit.V('inp', 'Vinp', circuit.gnd, 0.5)
circuit.V('inn', 'Vinn', circuit.gnd, 0.5)
circuit.V('bias1', 'Vbias1', circuit.gnd, 0.4)
circuit.V('bias2', 'Vbias2', circuit.gnd, 0.72)
circuit.V('bias3', 'Vbias3', circuit.gnd, 0.63)
# Tail Current Source
# MOSFET syntax: name, drain, gate, source, bulk, model, w, l
circuit.MOSFET('0', 'N_tail', 'Vbias1', circuit.gnd, circuit.gnd, model='nmos_model', w=10e-6, l=0.045e-6)
# Differential Input Pair
circuit.MOSFET('1', 'N_cas_n1', 'Vinp', 'N_tail', 'N_tail', model='nmos_model', w=10e-6, l=0.045e-6)
circuit.MOSFET('2', 'N_cas_n2', 'Vinn', 'N_tail', 'N_tail', model='nmos_model', w=10e-6, l=0.045e-6)
# NMOS Cascode Stage
circuit.MOSFET('3', 'N_out_l', 'Vbias2', 'N_cas_n1', 'N_cas_n1', model='nmos_model', w=10e-6, l=0.045e-6)
circuit.MOSFET('4', 'Vout', 'Vbias2', 'N_cas_n2', 'N_cas_n2', model='nmos_model', w=10e-6, l=0.045e-6)
# PMOS Cascode Stage
circuit.MOSFET('5', 'N_out_l', 'Vbias3', 'N_cas_p1', 'N_cas_p1', model='pmos_model', w=20e-6, l=0.045e-6)
circuit.MOSFET('6', 'Vout', 'Vbias3', 'N_cas_p2', 'N_cas_p2', model='pmos_model', w=20e-6, l=0.045e-6)
# PMOS Current Mirror Load
circuit.MOSFET('7', 'N_cas_p1', 'N_out_l', 'Vdd', 'Vdd', model='pmos_model', w=20e-6, l=0.045e-6)
circuit.MOSFET('8', 'N_cas_p2', 'N_out_l', 'Vdd', 'Vdd', model='pmos_model', w=20e-6, l=0.045e-6)
# Operating Point Analysis
simulator = circuit.simulator()

try:
    analysis = simulator.operating_point()
    fopen = open("gemini-3.6-flash_no_vlm/p52/0/p52_0_0_op.txt", "w")
    for node in analysis.nodes.values(): 
        fopen.write(f"{str(node)}\t{float(analysis[str(node)][0]):.6f}\n")
    fopen.close()
except Exception as e:
    print("Analysis failed due to an error:")
    print(str(e))
