"""Offline regression test; no Cadence license or PDK needed."""
import csv
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import ctle_ind_single as core

# Mirrors actual load connections; a minimal test deck, not the physical PDK.
DECK = '''simulator lang=spectre
include "{model}" section=top_tt
V0 (vdd 0) vsource dc=Vdd
V1 (nodeA 0) vsource dc=Vin mag=Vdc phase=0
V2 (nodeB 0) vsource dc=Vin mag=Vdc phase=180
M2 (outp nodeA s1 s1) nmos_rf_ulvt_nw wr=W lr=L nr=8 multi=1
M3 (outn nodeB s2 s2) nmos_rf_ulvt_nw wr=W lr=L nr=8 multi=1
I1 (s1 0) isource dc=ibias
I2 (s2 0) isource dc=ibias
R1 (mid1 outp) resistor r=RL
R2 (mid2 outn) resistor r=RL
L1 (mid1 vdd) inductor l=IND
L2 (vdd mid2) inductor l=IND
C1 (outp 0) capacitor c=CL
C2 (outn 0) capacitor c=CL
R3 (s1 s2) resistor r=Rs
C3 (s1 s2) capacitor c=CS
'''

class SweepTest(unittest.TestCase):
    def test_plan(self):
        plan = core.build_plan()
        self.assertEqual(plan['count'], 49)
        self.assertEqual(len(plan['levels']), 7)
        base = plan['baseline']
        rows = [row['parameters'] for row in plan['samples']]
        self.assertEqual(len({tuple(row[k] for k in base) for row in rows}),49)
        self.assertEqual(sum(all(row[k]==base[k] for k in base) for row in rows),1)
        for row in rows:
            self.assertLessEqual(sum(row[k]!=base[k] for k in base),1)
        for k, vals in plan['levels'].items():
            self.assertEqual(len(vals),7)
            self.assertEqual(vals[0], plan['policies'][k]['min'])
            self.assertEqual(vals[-1], plan['policies'][k]['max'])
        for field in ['w_finger_m','l_m']:
            spec=next(s for s in core.SPEC['topology']['parameters'] if s['field']==field)
            for v in plan['levels'][field]:
                self.assertTrue(math.isclose(v/spec['step'],round(v/spec['step']),rel_tol=1e-12))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'scan.json'
            config=core.load_json(core.SCAN_CONFIG)
            config['points_per_parameter']=3
            config['inductance_exploratory_range_h']=None
            core.save_json(path,config)
            with patch.object(core,'SCAN_CONFIG',path):
                p=core.build_plan()
                self.assertEqual(p['count'],18)
                self.assertNotIn('ind_h',p['levels'])
                self.assertTrue(all(r['parameters']['ind_h']==1.8e-9 for r in p['samples']))
    def test_prepare_and_publish(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); model=root/'model.scs'; model.touch()
            source=root/'netlist'; source.write_text(DECK.format(model=model))
            original=source.read_bytes()
            with patch.object(core,'ADE_NETLIST',source), patch.dict(core.CFG,{'model_include':str(model)}), patch.dict(os.environ,{'CTLE_IND_OUTPUT':str(root/'out')},clear=True), patch.object(core.shutil,'which',return_value='/dummy/executable'), patch.object(core.subprocess,'run') as run:
                run.return_value.returncode=0; run.return_value.stdout='MOCK ONLY'
                batch=core.prepare()
                plan=core.get_plan(batch); work=batch/'CTLE_Work'
                self.assertIn('ctleSweepCount=49', (work/'mapping.il').read_text())
                for idx,row in enumerate(plan['samples']):
                    p=row['parameters']; d=work/core.SECTION/p['sample_id']
                    text=(d/'input.scs').read_text()
                    self.assertEqual(text.count('inductor l=IND'),2)
                    self.assertEqual(text.count('nr=8 multi=1'),2)
                    self.assertIn('acResp ac start=100k stop=100G dec=200',text)
                    decl=next(l for l in text.splitlines() if l.startswith('parameters '))
                    actual=float(core.attribute(decl,'IND'))
                    self.assertEqual(actual,p['ind_h'])
                    self.assertEqual(float(core.attribute(decl,'Rs')),p['rs_ohm'])
                    # 48 synthetic complete AC samples and 1 simulated failure.
                    core.save_json(d/'execution.json',{'status':'completed' if idx<48 else 'sim_error','returncode':0 if idx<48 else 2,'seconds':1.0})
                    if idx<48:
                        f=core.GRID; z=np.zeros_like(f); one=np.ones_like(f)
                        np.savetxt(d/'ac.tsv',np.column_stack([f, .5*one,z,f,-.5*one,z,f,-one,z,f,one,z]))
                        (d/'dc.tsv').write_text('dc_analysis\t1\nac_analysis\t1\n')
                self.assertEqual(source.read_bytes(),original)
                self.assertEqual(core.finish(batch),1)
                out=batch/'CTLE_Dataset'/core.SECTION
                for name,n in [('parameters',49),('validation',49),('circuit_op',49),('mos_op',98)]:
                    with (out/(name+'.csv')).open() as f: self.assertEqual(len(list(csv.DictReader(f))),n)
                with np.load(out/'ac_response.npz',allow_pickle=False) as data:
                    self.assertEqual(data['H_real'].shape,(48,1201))
                    self.assertTrue(np.all(data['H_real']==-2))
                    self.assertEqual(data['sample_ids'][-1],'IND_000048')
                self.assertEqual(np.load(batch/'CTLE_Dataset'/'frequency.npy').shape,(1201,))

if __name__=='__main__': unittest.main()
