"""Synthetic smoke test only; does not touch repository data."""
from pathlib import Path
import tempfile, json, subprocess, sys
import numpy as np
import pandas as pd
from ctle_dataset_loader import load_dataset,PARAMS, RULES,assign_duplicate_groups
from stage4ab_joint_validation import EXPECTED_CFG

def test():
    with tempfile.TemporaryDirectory() as tmp:
        project=Path(tmp); root=project/'dataset/setup/stage4/SD-CTLE/stage4a'; root.mkdir(parents=True)
        names=PARAMS['SD-CTLE']; f=np.logspace(5,11,1201); vals=[1e-6,6e-8,200,500,1e-13,5e-4]
        specs={k:{'min':v*.8,'max':v*1.2} for k,v in zip(names,vals)}
        cfg=dict(EXPECTED_CFG,provenance={'resolved_model_files':[{'sha256':'mock'}]},validation_rules={'mock':True})
        top={'ports':{'in_p':'net3','in_n':'net4','out_p':'Vout+','out_n':'Vout-'},'response_definition':'(out_p-out_n)/(in_p-in_n)','devices':[{'name':'M2'},{'name':'M3'}],'parameters':[dict(field=k,**v) for k,v in specs.items()]}
        (root/'config.json').write_text(json.dumps(cfg));(root/'topology.json').write_text(json.dumps(top));(root/'template.scs').write_text('// mock\n')
        ids=['A','B']; plan=[]
        for i,sid in enumerate(ids,1):
            d=root/'_checkpoints'/f'batch_{i:03d}'/'data';d.mkdir(parents=True)
            np.save(d/'frequency.npy',f);h=(1+1j*f/1e10)[None,:];mag=20*np.log10(abs(h));ph=np.angle(h,deg=True)+360
            np.savez_compressed(d/'ac_response.npz',sample_ids=np.array([sid]),H_real=h.real,H_imag=h.imag,magnitude_db=mag,phase_deg=ph)
            par=dict(sample_id=sid,**dict(zip(names,vals)));v=dict(sample_id=sid,**{k:'pass' for k in RULES},run_status='completed',region_pass='unknown',failure_reason='',ac_data_pass='pass',numeric_op_pass='true');m=dict(**par,sampling_group='global_lhs',batch_id=str(i),run_status='completed',spectre_status='completed',ac_data_pass='pass',op_data_pass='pass',numeric_op_pass='true')
            for name,rows in [('parameters',[par]),('validation',[v]),('sampling_manifest',[m]),('circuit_op',[dict(sample_id=sid,vdd_v=.9,vin_p_v=.5,vin_n_v=.5,i_vdd_a=.001,p_vdd_w=.0009)]),('mos_op',[dict(sample_id=sid,device_name=k,vgs_v=.5,vds_v=.5,vth_v=.4,vdsat_v=.2,saturation_margin_v=.3,id_a=.0005) for k in ('M2','M3')]),('response_metrics',[dict(sample_id=sid,lf_gain_db=mag[0,0],peak_gain_db=mag.max(),peaking_db=mag.max()-mag[0,0],peak_frequency_hz=f[-1])])]:pd.DataFrame(rows).to_csv(d/(name+'.csv'),index=False)
            (d.parent/'summary.json').write_text(json.dumps({'attempted_count':1,'ac_valid_count':1,'numeric_op_pass_count':1}))
            plan.append(dict(parameters=par,sampling_group='global_lhs',batch_id=str(i)))
        (root/'sampling_plan.json').write_text(json.dumps(dict(samples=plan,groups=[dict(name='global_lhs',count=2,parameter_specs=specs)])))
        blocks=load_dataset(project,'SD-CTLE','4A','numeric_op_pass');assert len(blocks)==2 and all(b.index.selected.all() for b in blocks);assert blocks[0].index.duplicate_group.iloc[0]==blocks[1].index.duplicate_group.iloc[0]
        out=project/'audit'; run=subprocess.run([sys.executable,str(Path(__file__).with_name('stage4ab_joint_validation.py')),'--project',str(project),'--output',str(out),'--topology','SD-CTLE','--stage','4A'],capture_output=True,text=True)
        print(run.stdout); print(run.stderr)
        assert run.returncode==2,'small fixture should fail expected counts';summary=json.loads((out/'validation_summary.json').read_text());assert summary['total_npz_rows']==2
        metrics=pd.read_csv(out/'response_consistency_summary.csv');assert (metrics.loc[metrics.metric=='phase_deg','samples_over_tolerance']==0).all()
        issues=pd.read_csv(out/'issues.csv');assert not issues.message.str.contains('checks failed|TypeError|KeyError|ValueError|AttributeError').any(),issues
        assert (out/'validation_upload.zip').exists();print('SYNTHETIC SMOKE TEST PASSED')
if __name__=='__main__':test()
