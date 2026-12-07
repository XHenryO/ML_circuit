"""Regression tests; no Cadence installation required."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import ctle_ind_five as core

NETLIST = '''simulator lang=spectre
parameters n=4 W=1.61u L=30n Vdd=0.9 Vin=0.5 Vdc=0.5 CL=40f RL=336 Rs=298 CS=74f ibias=1m IND=200p
include "{model}" section=top_tt
V0 (vdd 0) vsource dc=Vdd
V1 (nodeA 0) vsource dc=Vin mag=Vdc phase=0
V2 (nodeB 0) vsource dc=Vin mag=Vdc phase=180
M2 (outp nodeA s1 s1) nmos_rf_ulvt_nw wr=W lr=L nr=8 multi=1
M3 (outn nodeB s2 s2) nmos_rf_ulvt_nw wr=W lr=L nr=8 multi=1
I1 (s1 0) isource dc=ibias
I2 (s2 0) isource dc=ibias
R1 (vdd mid1) resistor r=RL
R2 (vdd mid2) resistor r=RL
L1 (mid1 outp) inductor l=IND
L2 (mid2 outn) inductor l=IND
C1 (outp 0) capacitor c=CL
C2 (outn 0) capacitor c=CL
R3 (s1 s2) resistor r=Rs
C3 (s1 s2) capacitor c=CS
'''

class PreflightTest(unittest.TestCase):
    def test_select_exact_design_not_stale_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            design = Path(tmp)/'netlist'
            stale = Path(tmp)/'input.scs'
            design.write_text('actual design')
            stale.write_text('old deck')
            with patch.object(core,'ADE_NETLIST',design), patch.dict(os.environ,{},clear=True):
                self.assertEqual(core.select_netlist(),design.resolve())
                design.unlink()
                with self.assertRaisesRegex(ValueError,'no automatic fallback'):
                    core.select_netlist()

    def test_unused_n_and_true_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)/'model.scs'
            model.touch()
            source = Path(tmp)/'netlist'
            template = NETLIST.format(model=model)
            with patch.dict(core.CFG,{'model_include':str(model)}), patch.dict(os.environ,{},clear=True):
                def prepare(text):
                    source.write_text(text)
                    topology=core.load_json(core.ROOT/'ctle_ind_v03.json')['topology']
                    lines,params,_=core.prepare_netlist(source,topology)
                    return lines,params,topology
                lines,params,topology=prepare(template)
                self.assertNotIn('n',params)
                self.assertEqual(params['IND'],'ind_h')
                self.assertEqual(topology['devices'][0]['nr'],8)
                self.assertEqual(topology['ports']['in_p'],'nodeA')
                for i in range(1,6):
                    result=core.render(lines,params,core.candidate(i),topology)
                    self.assertIn('n=4',result)
                    self.assertEqual(result.count('nr=8 multi=1'),2)
                with self.assertRaisesRegex(ValueError,'resolved 4.0'):
                    prepare(template.replace('nr=8','nr=4',1))
                with self.assertRaisesRegex(ValueError,'resolved 4.0'):
                    prepare(template.replace('nr=8','nr=n',1))
                _,_,topology=prepare(template.replace('n=4','n=4 fingers=8 mult=1').replace('nr=8 multi=1','nr=fingers multi=mult'))
                self.assertEqual(topology['devices'][0]['nr'],8)

    def test_ade_fragment_parameter_declarations(self):
        import math
        import re
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)/'model.scs'
            model.touch()
            source = Path(tmp)/'netlist'
            template = NETLIST.format(model=model)
            complete = template.splitlines()[1]
            variants = [
                template.replace(complete+'\n', ''),
                template.replace(complete, 'parameters n=4 W=1u\nparameters\tRs=123 // Vdd=99'),
                template.replace(complete, 'parameters n=4'),
                template,
                # Actual uploaded result: inductors between Vdd and RL.
                template.replace(complete+'\n', '').replace('R1 (vdd mid1)', 'R1 (mid1 outp)').replace('R2 (vdd mid2)', 'R2 (mid2 outn)').replace('L1 (mid1 outp)', 'L1 (mid1 vdd)').replace('L2 (mid2 outn)', 'L2 (vdd mid2)'),
            ]
            with patch.dict(core.CFG,{'model_include':str(model)}), patch.dict(os.environ,{},clear=True):
                for variant in variants:
                    source.write_text(variant)
                    topology=core.load_json(core.ROOT/'ctle_ind_v03.json')['topology']
                    lines,params,_=core.prepare_netlist(source,topology)
                    for idx in range(1,6):
                        point=core.candidate(idx)
                        result=core.render(lines,params,point,topology)
                        declarations={}
                        for line in result.splitlines():
                            code=line.split('//',1)[0].strip()
                            if re.match(r'parameters\s+',code):
                                for key,val in re.findall(r'([A-Za-z_]\w*)\s*=\s*(\S+)',code):
                                    self.assertNotIn(key,declarations)
                                    declarations[key]=val
                        for key,field in params.items():
                            self.assertTrue(math.isclose(float(declarations[key]),dict(core.CFG,**point)[field]))
                        self.assertEqual(result.count('nr=8 multi=1'),2)
                        self.assertEqual(result.count('inductor l=IND'),2)
                        self.assertTrue(math.isclose(float(declarations['IND']),1.8e-9))
                        self.assertEqual(point['ind_h'],1.8e-9)
                        self.assertIn('acResp ac start=100k stop=100G dec=200',result)
                    self.assertEqual(source.read_text(),variant)

if __name__ == '__main__':
    unittest.main()
