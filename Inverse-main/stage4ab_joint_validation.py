"""Stage 4A+B engineering audit. Writes only a new output directory.
No Spectre, no source rewrites, no subsampling, no interpolation of stored grids.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json, platform, re, subprocess, sys, traceback, zipfile
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from ctle_dataset_loader import (VERSION,TOPOLOGIES,PARAMS,HIST,RULES,discover,load_block,
                                 read_csv,jread,sha,truth,numeric,gate,assign_duplicate_groups,digest_numbers)

EXPECTED_HIST=dict(zip(TOPOLOGIES,(1007,1165,1144,1388)))
CFG_FIELDS=('pdk_library','mos_cell','model_section','corner','temperature_c','tnom_c','vdd_v','vin_cm_v','vac_per_side_v','phase_plus_deg','phase_minus_deg','source_resistance_per_side_ohm','cl_per_output_f','output_external_resistance_ohm','number_of_fingers','multiplicity','f_start_hz','f_stop_hz','ac_sweep','points_per_decade','expected_points','reltol','vabstol_v','iabstol_a')
EXPECTED_CFG=dict(zip(CFG_FIELDS,('tsmcN28','nmos_rf_ulvt_nw','top_tt','TT',27,27,.9,.5,.5,0,180,0,4e-14,None,8,1,1e5,1e11,'log',200,1201,.001,1e-6,1e-12)))
LEVEL={'PASS':0,'PASS_WITH_WARNINGS':1,'NOT_VERIFIED':2,'FAIL':3}
OUTPUTS=('file_manifest','data_integrity_summary','simulation_config_comparison','frequency_axis_check','response_consistency_summary','parameter_validation','op_validation_summary','duplicate_summary','duplicate_sample_details','invalid_sample_details','dataset_index','batch_validation','issues','source_code_evidence','attempt_index')

def plain(x):
    if isinstance(x,(np.integer,)): return int(x)
    if isinstance(x,(np.bool_,)): return bool(x)
    if isinstance(x,(np.floating,float)): return float(x) if np.isfinite(x) else None
    if isinstance(x,Path): return str(x)
    if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [plain(y) for y in x]
    return x

def stats(a):
    a=np.abs(np.asarray(a,float)); a=a[np.isfinite(a)]
    if not len(a): return {'points_compared':0}
    q=np.quantile(a,[.5,.95,.99,.999]); return dict(points_compared=len(a),max_abs=a.max(),mae=a.mean(),rmse=np.sqrt(np.mean(a*a)),q50=q[0],q95=q[1],q99=q[2],q999=q[3])

def batch_id(x):
    s=str(x); m=re.fullmatch(r'(?:batch_)?0*(\d+)',s)
    return str(int(m[1])) if m else s

def similar_value(a,b,rtol=1e-12):
    try: return bool(np.isclose(float(a),float(b),rtol=rtol,atol=0))
    except (TypeError,ValueError): return a==b

def group_specs(plan,top):
    raw=plan.get('groups',[]); groups={g.get('name'):g for g in raw} if isinstance(raw,list) else raw
    defaults={p['field']:p for p in top.get('parameters',[]) if isinstance(p,dict) and 'field' in p}
    result={}
    for g,sp in groups.items():
        if not isinstance(sp,dict): continue
        bounds=next((sp[k] for k in ('bounds','bounds_si','parameter_specs','bounds_and_steps') if isinstance(sp.get(k),(dict,list))),{})
        if isinstance(bounds,list): bounds={v['field']:v for v in bounds if isinstance(v,dict) and 'field' in v}
        result[g]={}
        for k,v in bounds.items():
            if isinstance(v,(list,tuple)) and len(v)>=2: result[g][k]={'min':v[0],'max':v[1],'step':v[2] if len(v)>2 else defaults.get(k,{}).get('step')}
            elif isinstance(v,dict): result[g][k]={**defaults.get(k,{}),**v}
    return defaults, result,groups

def read_plan(path):
    p=jread(path); rows=[]
    for x in p.get('samples',[]):
        if not isinstance(x,dict): continue
        row={**x,**x.get('parameters',{})} if isinstance(x.get('parameters',{}),dict) else x
        if 'sample_id' in row: rows.append(row)
    df=pd.DataFrame(rows)
    if not df.empty:
        df=df.set_index('sample_id',drop=False)
        manifest=pd.DataFrame(p.get('manifest',[]))
        if 'sample_id' in manifest and not manifest.sample_id.duplicated().any():
            manifest=manifest.set_index('sample_id')
            for k in ('sampling_group','batch_id'):
                if k not in df and k in manifest:df[k]=manifest[k].reindex(df.index)
    return p,df

class Audit:
    def __init__(self,args):
        self.a=args; self.root=Path(args.project).resolve(); self.out=Path(args.output).resolve() if args.output else self.root/'dataset'/'analysis'/'stage4ab'/'validation'
        if self.out.exists() and any(self.out.iterdir()): raise FileExistsError(f'Output not empty: {self.out}; choose --output NEW_DIRECTORY (no overwrite).')
        setup=self.root/'dataset'/'setup'
        if self.out==setup or setup in self.out.parents: raise ValueError('Output must not be inside raw dataset/setup')
        self.out.mkdir(parents=True,exist_ok=True); self.rows={k:[] for k in OUTPUTS}; self.indices=[]; self.hashes={}; self.canonical=None; self.configs=[]; self.stage_roots={}; self.phase_low=[]
    def path(self,p):
        try:return str(Path(p).relative_to(self.root))
        except ValueError:return str(p)
    def add(self,table,**row): self.rows[table].append(row)
    def issue(self,t,s,p,level,msg):
        self.add('issues',topology=t,stage=s,source=self.path(p),level=level,message=msg); print(f'  [{level}] {msg}',flush=True)
    def hash(self,p):
        p=Path(p)
        if p not in self.hashes: self.hashes[p]=sha(p)
        return self.hashes[p]
    def manifest(self,p,t,s):
        p=Path(p)
        if not p.is_file():return
        if any(x['path']==self.path(p) for x in self.rows['file_manifest']):return
        self.add('file_manifest',topology=t,stage=s,path=self.path(p),size_bytes=p.stat().st_size,sha256=self.hash(p))
    def block(self,b):
        src=b.source;t=src.topology;s=src.stage;d=src.data; formal=s.startswith('4'); rel=self.path(d); idx=b.index; n=len(idx)
        print(f'[{t} {s}] {rel}: {n} NPZ rows',flush=True)
        issue=lambda l,m:self.issue(t,s,d,l,m)
        def flag(mask,reason,level='FAIL'):
            mask=np.asarray(mask,bool)
            if mask.any():
                issue(level,f'{reason}: {int(mask.sum())} samples')
                for row in idx.loc[mask,['uid','sample_id','npz_row']].to_dict('records'):self.add('invalid_sample_details',topology=t,stage=s,source=rel,level=level,reason=reason,**row)
                if level=='FAIL': idx.loc[mask,'data_quality']='FAIL'
        idx['data_quality']='PASS'
        for l,m in b.issues: issue(l,m)
        if any(l=='FAIL' for l,_ in b.issues):idx['data_quality']='FAIL'
        for p in d.iterdir():
            if p.is_file():self.manifest(p,t,s)
        for p in src.metadata.iterdir():
            if p.is_file(): self.manifest(p,t,s)
        if src.checkpoint:
            for p in d.parent.glob('*.json'):self.manifest(p,t,s)
        # Configuration provenance: comparison of metadata, not a claim of physical verification.
        c=b.config; top=b.topology; model=c.get('provenance',{}).get('resolved_model_files') or []
        rec={k:c.get(k) for k in CFG_FIELDS}; rec.update(model_sha256=';'.join(str(x.get('sha256','')) for x in model),ports=json.dumps(top.get('ports'),sort_keys=True),response_definition=top.get('response_definition'),validation_rules=json.dumps(c.get('validation_rules'),sort_keys=True),model_include=c.get('model_include'),spectre_version=c.get('provenance',{}).get('spectre_version'),devices=json.dumps(top.get('devices',[]),sort_keys=True),fixed_design_variables=json.dumps(top.get('fixed_design_variables',{}),sort_keys=True),topology_config_sha256=top.get('config_sha256'),topology_template_sha256=top.get('template_sha256'))
        missing=[k for k in CFG_FIELDS if k not in c]; diffs=[k for k in CFG_FIELDS if k in c and not similar_value(c[k],EXPECTED_CFG[k])]
        if missing:issue('NOT_VERIFIED','configuration fields missing: '+','.join(missing))
        if diffs:issue('FAIL' if formal else 'NOT_VERIFIED','external config differs from Stage4 reference: '+','.join(diffs))
        if rec['response_definition']!='(out_p-out_n)/(in_p-in_n)':issue('NOT_VERIFIED','response definition not confirmed by topology metadata')
        cfgpath=src.metadata/'config.json'; template=next((x for x in (d/'template.scs',src.metadata/'template.scs') if x.is_file()),None)
        for key,p in [('config_sha256',cfgpath),('template_sha256',template)]:
            if p and p.is_file() and top.get(key) and self.hash(p)!=top[key]:issue('NOT_VERIFIED',f'{key} mismatch; investigate Git text conversion or metadata revision')
        rec['template_path']=self.path(template) if template else ''; rec['metadata_missing']=';'.join(missing);rec['metadata_diff']=';'.join(diffs)
        if template:
            text=template.read_text(encoding='utf-8',errors='replace'); rec['template_evidence']='\n'.join(x.strip() for x in text.splitlines() if re.search(r'\bnr\s*=|\bmulti\s*=|vsource|\bCL\b|\binclude\b|\btemp\s*=',x,re.I))[:8000]
            mos_lines=[x for x in text.splitlines() if re.search(r'\bnmos_rf_ulvt_nw\b',x)]
            rec['template_mos_count']=len(mos_lines)
            if formal and len(mos_lines)!=(4 if t=='CTLE-Path' else 2):issue('NOT_VERIFIED','template MOS count not as expected; inspect netlist syntax')
            if formal and mos_lines and any(not re.search(r'\bnr\s*=\s*8(?:\s|$)',x) or not re.search(r'\bmulti\s*=\s*1(?:\s|$)',x) for x in mos_lines):issue('NOT_VERIFIED','template MOS nr/multi not confirmed on instance line')
            rec['symbolic_load_count']=len(re.findall(r'\bcapacitor\s+c\s*=\s*CL(?:\s|$)',text))
            if formal and rec['symbolic_load_count']!=2:issue('NOT_VERIFIED','two symbolic output CL loads not confirmed')
        else:issue('NOT_VERIFIED','template.scs unavailable for configuration cross-check')
        self.add('simulation_config_comparison',topology=t,stage=s,source=rel,**rec); self.configs.append((t,s,rel,rec))
        f=b.frequency; expected=np.logspace(5,11,1201); grid=(f.shape==expected.shape and np.isfinite(f).all() and np.all(np.diff(f)>0) and np.allclose(f,expected,rtol=self.a.frequency_rtol,atol=0))
        if self.canonical is None and grid:self.canonical=f.copy()
        equal=self.canonical is not None and np.array_equal(f,self.canonical)
        self.add('frequency_axis_check',topology=t,stage=s,source=rel,points=len(f),start=f[0] if len(f) else None,stop=f[-1] if len(f) else None,strict_increasing=bool(np.all(np.diff(f)>0)),expected_grid=bool(grid),canonical_exact=bool(equal),max_relative_error=float(np.max(np.abs(f/expected-1))) if f.shape==expected.shape else None)
        if not grid or not equal:issue('FAIL','frequency grid mismatch; no resampling');idx['data_quality']='FAIL'
        flag(~idx.response_numeric_valid,'nonfinite or zero-magnitude point in complex response')
        flag(~idx.ac_valid,'NPZ row not AC valid')
        # Separate independent saved arrays from derived values.
        for name,stored,derived,tol in [('magnitude_db',b.saved_magnitude,b.magnitude_db,self.a.mag_tol),('phase_deg',b.saved_phase,b.phase_deg,self.a.phase_tol)]:
            if stored is None:
                self.add('response_consistency_summary',topology=t,stage=s,source=rel,metric=name,status='DERIVED_ONLY_NO_INDEPENDENT_ARRAY',points_compared=0,tolerance=tol);continue
            if stored.shape!=derived.shape:issue('FAIL',f'{name} saved array shape mismatch');continue
            err=stored.astype(float)-derived
            if name=='phase_deg':err=(err+180)%360-180
            bad=(~np.isfinite(err)|(np.abs(err)>tol)).any(1);flag(bad,name+' exceeds tolerance')
            self.add('response_consistency_summary',topology=t,stage=s,source=rel,metric=name,status='FAIL' if bad.any() else 'PASS',samples_over_tolerance=int(bad.sum()),tolerance=tol,**stats(err))
        v=b.tables.get('validation',pd.DataFrame()); m=b.tables.get('sampling_manifest',pd.DataFrame()); p=b.tables.get('parameters',pd.DataFrame()); mos=b.tables.get('mos_op',pd.DataFrame()); circuit=b.tables.get('circuit_op',pd.DataFrame()); met=b.tables.get('response_metrics',pd.DataFrame())
        ids=idx.sample_id.tolist(); a=v.reindex(ids); mm=m.reindex(ids); cc=circuit.reindex(ids)
        if not met.empty:
            met=met.reindex(ids)
            if formal and not {'lf_gain_db','peak_gain_db','peaking_db','peak_frequency_hz'}.issubset(met.columns):issue('NOT_VERIFIED','response_metrics lacks key independent scalar columns')
            mag=b.magnitude_db
            with np.errstate(invalid='ignore'):
                ix=np.argmax(mag,axis=1); pk=mag[np.arange(n),ix]; lf=mag[:,0]
            metrics={'lf_gain_db':lf,'peak_gain_db':pk,'peaking_db':pk-lf,'peak_frequency_hz':f[ix]}
            if grid:
                for g in (10,25,40,50):
                    j=np.searchsorted(f,g*1e9); x=(np.log10(g*1e9)-np.log10(f[j-1]))/(np.log10(f[j])-np.log10(f[j-1]));metrics[f'gain_{g}ghz_db']=mag[:,j-1]*(1-x)+mag[:,j]*x
            for k,derived in metrics.items():
                if k not in met: continue
                saved=pd.to_numeric(met[k],errors='coerce').to_numpy();err=saved-derived;tol=self.a.mag_tol
                if k.endswith('_hz'):err=err/np.maximum(abs(derived),1);tol=self.a.frequency_rtol
                bad=idx.ac_valid.to_numpy() & (~np.isfinite(err)|(np.abs(err)>tol));flag(bad,k+' cross-check mismatch')
                self.add('response_consistency_summary',topology=t,stage=s,source=rel,metric=k,status='FAIL' if bad.any() else 'PASS',tolerance=tol,samples_over_tolerance=int(bad.sum()),**stats(err))
        # A low-frequency polarity diagnostic is evidence only, not a sign correction.
        low=b.phase_deg[:,0]; self.add('response_consistency_summary',topology=t,stage=s,source=rel,metric='low_frequency_phase_diagnostic',status='REVIEW_PHYSICAL_POLARITY',near_zero=int((abs(low)<=5).sum()),near_180=int((abs(abs(low)-180)<=5).sum()),median_deg=np.median(low))
        # Plan vs actual by ID, and group-specific bounds; never use global bounds to reject authorized extensions.
        plan={}; plan_df=pd.DataFrame(); planpath=src.metadata/'sampling_plan.json'
        if planpath.is_file():plan,plan_df=read_plan(planpath)
        defaults,groups,raw_groups=group_specs(plan,top)
        if formal and (plan_df.empty or plan_df.index.duplicated().any()):issue('NOT_VERIFIED','sampling plan sample IDs unavailable or nonunique')
        if not plan_df.empty and not plan_df.index.duplicated().any():
            aa=plan_df.reindex(ids)
            if all(k in aa for k in b.parameter_names):flag(~np.isclose(b.parameters,numeric(aa,b.parameter_names),rtol=self.a.param_rtol,atol=0).all(1),'planned parameter mismatch')
            else:issue('NOT_VERIFIED','plan parameter schema not recognized')
            if 'sampling_group' in aa and 'sampling_group' in mm:flag(aa.sampling_group.to_numpy()!=mm.sampling_group.to_numpy(),'plan/manifest sampling group mismatch')
            if 'batch_id' in aa and 'batch_id' in mm:flag(aa.batch_id.map(batch_id).to_numpy()!=mm.batch_id.map(batch_id).to_numpy(),'plan/manifest batch mismatch')
        for j,k in enumerate(b.parameter_names):
            values=b.parameters[:,j]; spec=defaults.get(k,{}); bad=~np.isfinite(values)|(values<=0); geom=np.zeros(n,bool); stepbad=np.zeros(n,bool); boundbad=np.zeros(n,bool); known=np.zeros(n,bool)
            if k in ('w_finger_m','ws_finger_m'):geom=(values<2.7e-7*(1-1e-10))|(values>2.701e-6*(1+1e-10))
            if k in ('l_m','ls_m'):geom=(values<2.7e-8*(1-1e-10))|(values>2.1601e-7*(1+1e-10))
            for g in idx.sampling_group.unique():
                sel=idx.sampling_group.eq(g).to_numpy(); ss=groups.get(g,{}).get(k,{})
                if formal and not ss:continue
                if not formal:ss=spec
                lo=ss.get('min',ss.get('low')); hi=ss.get('max',ss.get('high')); step=ss.get('step',spec.get('step'))
                if lo is not None and hi is not None:
                    try:
                        lo=float(lo);hi=float(hi);known|=sel;boundbad|=sel&((values<lo-abs(lo)*self.a.param_rtol)|(values>hi+abs(hi)*self.a.param_rtol))
                    except (ValueError,TypeError):pass
                if step:
                    try:
                        q=values/float(step);stepbad|=sel&(abs(q-np.rint(q))>1e-6)
                    except (ValueError,TypeError):pass
            flag(bad|geom,k+' nonpositive/nonfinite or PDK geometry limit');flag(boundbad,k+' configured bounds exceeded','FAIL' if formal else 'PASS_WITH_WARNINGS');flag(stepbad,k+' grid step exceeded','FAIL' if formal else 'PASS_WITH_WARNINGS')
            self.add('parameter_validation',topology=t,stage=s,source=rel,parameter=k,unit=k.rsplit('_',1)[-1],observed_min=np.nanmin(values),observed_max=np.nanmax(values),declared_min=spec.get('min'),declared_max=spec.get('max'),sampling=spec.get('distribution'),step=spec.get('step'),nonpositive_or_missing=int(bad.sum()),geometry_violations=int(geom.sum()),bounds_checked=int(known.sum()),bounds_violations=int(boundbad.sum()),step_violations=int(stepbad.sum()))
            if formal and not known.all():issue('NOT_VERIFIED',f'{k}: group bounds unavailable for {int((~known).sum())} rows')
        # MOS OP completeness requires expected device names and finite primitive data.
        expected_devices={x['name'] for x in top.get('devices',[]) if 'name' in x} or ({'M2','M3','M6','M7'} if t=='CTLE-Path' else {'M2','M3'})
        core=('vgs_v','vds_v','vth_v','vdsat_v','saturation_margin_v','id_a'); raw_op=set()
        if not mos.empty and {'sample_id','device_name',*core}.issubset(mos.columns):
            mos=mos.copy(); mos['finite_core']=np.isfinite(numeric(mos,core)).all(1)
            if mos.duplicated(['sample_id','device_name']).any():issue('FAIL','duplicate MOS OP sample/device key')
            if not v.empty and not set(mos.sample_id)<=set(v.index):issue('FAIL','MOS OP orphan IDs')
            for sid,sub in mos.groupby('sample_id',sort=False):
                if len(sub)==len(expected_devices) and set(sub.device_name)==expected_devices and sub.finite_core.all():raw_op.add(sid)
            for k in ('vgs_v','vds_v','vth_v','vdsat_v','saturation_margin_v','id_a'):
                x=pd.to_numeric(mos[k],errors='coerce');self.add('op_validation_summary',topology=t,stage=s,source=rel,metric=k,finite=int(np.isfinite(x).sum()),missing=int((~np.isfinite(x)).sum()),min=x.min(),max=x.max())
            vov=pd.to_numeric(mos.vgs_v,errors='coerce')-pd.to_numeric(mos.vth_v,errors='coerce');self.add('op_validation_summary',topology=t,stage=s,source=rel,metric='vov_v_derived_vgs_minus_vth',finite=int(np.isfinite(vov).sum()),min=vov.min(),max=vov.max())
            margin=pd.to_numeric(mos.vds_v,errors='coerce')-pd.to_numeric(mos.vdsat_v,errors='coerce'); err=margin-pd.to_numeric(mos.saturation_margin_v,errors='coerce');self.add('op_validation_summary',topology=t,stage=s,source=rel,metric='msat_crosscheck',**stats(err),over_tolerance=int((abs(err)>1e-6).sum()))
        else:issue('NOT_VERIFIED','MOS OP schema incomplete')
        idx['op_complete_measured']=idx.sample_id.isin(raw_op)
        flag(idx.op_complete_declared.eq(True)&~idx.op_complete_measured,'declared complete OP lacks finite MOS primitives','PASS_WITH_WARNINGS')
        if 'numeric_op_pass' in v:
            reconstructed=a.apply(gate,axis=1); known=reconstructed.notna(); mismatch=known & reconstructed.ne(idx.numeric_op_pass.to_numpy()) & idx.numeric_op_pass.notna().to_numpy();flag(mismatch,'recorded Numeric OP vs reconstructed flag gate')
        else:issue('PASS_WITH_WARNINGS','historical OP flags reconstructed; threshold equivalence not established')
        for k in RULES+('region_pass','dc_operating_valid','reliability_verified','release_verified'):
            if k in v:
                for val,count in v[k].value_counts(dropna=False).items():self.add('op_validation_summary',topology=t,stage=s,source=rel,metric=k,value=val,count=count)
        if all(k in cc for k in ('vdd_v','vin_p_v','vin_n_v','i_vdd_a','p_vdd_w')):
            vv=numeric(cc,('vdd_v','vin_p_v','vin_n_v','i_vdd_a','p_vdd_w'));err=vv[:,0]*vv[:,3]-vv[:,4]
            self.add('op_validation_summary',topology=t,stage=s,source=rel,metric='power_VDD_times_current',**stats(err),over_tolerance=int((abs(err)>1e-9).sum()))
            if formal:flag(~np.isclose(vv[:,:3],np.array([.9,.5,.5]),rtol=0,atol=1e-6).all(1),'DC supply/input common mode mismatch')
        # Store sparse complex anchors only for strict numeric duplicate candidate screening.
        idx['grid_key']=digest_numbers(f)
        for aj,j in enumerate(np.linspace(0,len(f)-1,5,dtype=int)):
            idx[f'anchor_r{aj}']=b.H_real[:,j];idx[f'anchor_i{aj}']=b.H_imag[:,j]
        # Summary and byte hashes (CRLF changes reported separately; never repair source).
        sumfile=(d.parent if src.checkpoint else src.root)/'summary.json'; summary=jread(sumfile) if sumfile.is_file() else {}
        if formal and not summary:issue('NOT_VERIFIED','summary.json missing')
        for mapping,base in [('data_sha256',d),('metadata_sha256',src.metadata)]:
            for name,expected_hash in (summary.get(mapping) or {}).items():
                pp=base/name
                if not pp.is_file():issue('FAIL',f'summary hash target missing: {name}');continue
                if self.hash(pp)!=expected_hash:
                    lfmatch=False
                    if pp.suffix.lower() in ('.csv','.json','.il','.scs'):
                        import hashlib
                        lfmatch=hashlib.sha256(pp.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected_hash
                    issue('PASS_WITH_WARNINGS' if lfmatch else 'FAIL',f'{mapping} mismatch: {name}'+(' (CRLF/LF only)' if lfmatch else ''))
        ac=int(idx.ac_valid.sum()); op=int(idx.numeric_op_pass.eq(True).sum()); attempted=len(v) if not v.empty else None
        spectre=int(m.spectre_status.eq('completed').sum()) if 'spectre_status' in m else None
        declared_op=int(v.op_data_pass.map(truth).eq(True).sum()) if 'op_data_pass' in v else None
        counts=dict(attempted_count=attempted,spectre_completed_count=spectre,ac_valid_count=ac,op_data_complete_count=declared_op,numeric_op_pass_count=int(v.numeric_op_pass.map(truth).eq(True).sum()) if 'numeric_op_pass' in v else None)
        for k,val in counts.items():
            if val is not None and k in summary and summary[k]!=val:issue('FAIL',f'summary count {k}: {summary[k]} vs {val}')
        if formal:
            planned=500 if src.checkpoint else (1000 if s=='4A' else 4000)
            if attempted!=planned or ac!=planned:issue('FAIL',f'planned {planned}, attempted {attempted}, AC valid {ac}')
            self.stage_roots[(t,s)]=src.root
        else:planned=None
        self.add('data_integrity_summary',topology=t,stage=s,source=rel,checkpoint=src.checkpoint,planned=planned,npz_rows=n,**counts,op_pass_ac_subset=op,op_unknown_ac=int(idx.numeric_op_pass.isna().sum()),op_complete_measured=int(idx.op_complete_measured.sum()),**{k+'_rows':len(b.tables[k]) if k in b.tables else None for k in ('parameters','validation','sampling_manifest','circuit_op','mos_op','response_metrics')},npz_dtype=str(b.H_real.dtype),id_alignment='explicit_sample_ids',source_status='NOT_VERIFIED' if any(l=='NOT_VERIFIED' for l,_ in b.issues) else 'CHECKED')
        for g,sub in m.groupby('batch_id',sort=True) if 'batch_id' in m else []:
            self.add('batch_validation',topology=t,stage=s,source=rel,batch_id=batch_id(g),attempted=len(sub),ac_valid=int(sub.ac_data_pass.map(truth).eq(True).sum()) if 'ac_data_pass' in sub else None,numeric_op_pass=int(sub.numeric_op_pass.map(truth).eq(True).sum()) if 'numeric_op_pass' in sub else None,kind='manifest')
        if not v.empty:
            idset=set(ids)
            for sid,row in v.iterrows():self.add('attempt_index',topology=t,stage=s,source=rel,sample_id=sid,in_npz=sid in idset,run_status=row.get('run_status'),ac_data_pass=row.get('ac_data_pass'),numeric_op_pass=row.get('numeric_op_pass'),failure_reason=row.get('failure_reason'))
        self.indices.append(idx)
    def stage_checks(self,index):
        for (t,s),root in self.stage_roots.items():
            issue=lambda l,m:self.issue(t,s,root,l,m)
            expected=2 if s=='4A' else 8
            rows=[r for r in self.rows['batch_validation'] if r['topology']==t and r['stage']==s and r['kind']=='manifest']
            counts={}
            for r in rows: counts[r['batch_id']]=counts.get(r['batch_id'],0)+r['attempted']
            if set(counts)!=set(str(i) for i in range(1,expected+1)) or any(x!=500 for x in counts.values()):issue('FAIL',f'Batch manifest expected {expected} x 500; observed {counts}')
            p=root/'sampling_plan.json'
            actual=[r for r in self.rows['attempt_index'] if r['topology']==t and r['stage']==s]; actual_ids=[r['sample_id'] for r in actual]
            if len(set(actual_ids))!=len(actual_ids):issue('FAIL','duplicate Sample ID across batches')
            if p.is_file():
                plan,df=read_plan(p)
                if not df.empty and set(df.index)!=set(actual_ids):issue('FAIL','sampling plan vs actual attempted ID set mismatch')
                if not df.empty and len(df)!=len(actual_ids):issue('FAIL','sampling plan count mismatch')
                # Compare plan's recorded source hashes to local source files where present.
                for filename,expected_hash in (plan.get('code_sha256') or {}).items():
                    if not isinstance(expected_hash,str):continue
                    candidates=[q for q in (self.root/'script'/filename,self.root/filename) if q.is_file()]
                    if not candidates:issue('NOT_VERIFIED','recorded source hash has no local file: '+filename);continue
                    if not any(self.hash(q)==expected_hash for q in candidates):
                        import hashlib
                        if any(hashlib.sha256(q.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected_hash for q in candidates):issue('PASS_WITH_WARNINGS','source hash differs only by CRLF: '+filename)
                        else:issue('NOT_VERIFIED','recorded source hash differs from local file: '+filename)
                # Compare groups using actual row counts; plans have different schemas.
                _,_,groups=group_specs(plan,{})
                got=index[(index.topology==t)&(index.stage==s)].groupby('sampling_group').size().to_dict()
                for g,sp in groups.items():
                    if isinstance(sp,dict) and 'count' in sp and got.get(g,0)!=sp['count']:issue('FAIL',f'sampling group {g}: plan={sp["count"]}, NPZ={got.get(g,0)}')
            cp=root/'_checkpoints'; parts=sorted(cp.glob('batch_*/data/ac_response.npz'))
            merged=root/'data'/'ac_response.npz'
            if not merged.is_file():issue('PASS_WITH_WARNINGS','checkpoint-only source; no merged archive; source not modified')
            # Compare retained checkpoints by ID and exact row values where both exist.
            if merged.is_file() and parts:
                with np.load(merged,allow_pickle=False) as z:
                    ids=z['sample_ids'].astype(str); lookup={x:j for j,x in enumerate(ids)}; mr=z['H_real']; mi=z['H_imag']
                seen=[]
                for pp in parts:
                    with np.load(pp,allow_pickle=False) as z:
                        bi=z['sample_ids'].astype(str); seen.extend(bi); absent=set(bi)-set(lookup)
                        if absent:issue('FAIL',f'{pp.parent}: checkpoint IDs missing in merged');continue
                        ix=[lookup[x] for x in bi]; equal=np.array_equal(mr[ix],z['H_real']) and np.array_equal(mi[ix],z['H_imag'])
                        self.add('batch_validation',topology=t,stage=s,source=self.path(pp),kind='checkpoint_vs_merged',exact_response_equal=equal,attempted=len(bi))
                        if not equal:issue('FAIL','checkpoint response differs from final archive')
                    for name in ('parameters','validation','sampling_manifest','circuit_op','mos_op','response_metrics'):
                        old=pp.parent/(name+'.csv'); new=root/'data'/(name+'.csv')
                        if old.is_file() and new.is_file():
                            a=read_csv(old); b=read_csv(new); keys=['sample_id','device_name'] if name=='mos_op' else ['sample_id']; a=a.sort_values(keys).reset_index(drop=True); b=b[b.sample_id.isin(a.sample_id)].sort_values(keys).reset_index(drop=True)
                            if set(a.columns)!=set(b.columns) or not a.equals(b.reindex(columns=a.columns)):issue('FAIL',f'checkpoint CSV differs from merged: {name}')
                if len(seen)!=len(set(seen)) or set(seen)!=set(ids):issue('FAIL','retained checkpoint union not equal to merged IDs')
            elif merged.is_file():
                issue('PASS_WITH_WARNINGS','individual checkpoint files absent after cleanup; cannot independently compare original batch arrays; use summary hashes and manifest')
            for summ in [root/'summary.json']+[x.parent.parent/'summary.json' for x in parts]:
                # paths above are normalized below for checkpoint data/../summary
                if not summ.is_file():continue
                sm=jread(summ)
                if summ==root/'summary.json':
                    if sm.get('cleanup_status') not in (None,'complete'):issue('PASS_WITH_WARNINGS','summary cleanup_status='+str(sm.get('cleanup_status')))
                    if sm.get('integrity_verified') is False:issue('FAIL','summary reports integrity_verified=false')
                    if isinstance(sm.get('batch_summaries'),list) and len(sm['batch_summaries'])!=expected:issue('FAIL','summary batch count mismatch')
                for bi,bs in enumerate(sm.get('batch_summaries',[]) if isinstance(sm.get('batch_summaries'),list) else [],1):
                    if not isinstance(bs,dict):continue
                    bid=bs.get('batch_id',str(bi)); self.add('batch_validation',topology=t,stage=s,source=self.path(summ),kind='recorded_batch_summary',**{k:v for k,v in bs.items() if isinstance(v,(int,float,str,bool)) and k not in ('topology','stage','source','kind')})
                    if bid is not None:
                        match=[r for r in rows if r['batch_id']==batch_id(bid)]
                        for k,target in [('attempted_count','attempted'),('ac_valid_count','ac_valid'),('numeric_op_pass_count','numeric_op_pass')]:
                            if k in bs and match and all(r.get(target) is not None for r in match) and bs[k]!=sum(r[target] for r in match):issue('FAIL',f'Batch {bid} summary/manifest mismatch {k}')
            for name in ('_work_tmp','_ocean_active.json','_checkpoints/final_pending','_checkpoints/final_tmp'):
                q=root/name
                if q.exists():issue('PASS_WITH_WARNINGS','residual runtime path: '+name)
            for q in root.rglob('*'):
                if q.is_dir() and q.name.lower()=='psf':issue('PASS_WITH_WARNINGS','residual PSF directory: '+self.path(q))
        # Formal external metadata and OP rules: compare with reference, distinguish topology-specific internals.
        formal=[x for x in self.configs if x[1].startswith('4')]
        if formal:
            ref=formal[0][3]
            for t,s,p,r in self.configs:
                for field in ('model_sha256','validation_rules','response_definition','ports'):
                    if not r.get(field) or r[field] in ('null',''):
                        self.issue(t,s,p,'NOT_VERIFIED',f'{field} absent');continue
                    if r[field]!=ref[field]:self.issue(t,s,p,'FAIL' if s.startswith('4') and field in ('model_sha256','response_definition') else 'NOT_VERIFIED',f'{field} differs from reference (inspect source; port names may be structural aliases)')
        # Report exact counts against recorded scope; historical counts are not assumed.
        for t in TOPOLOGIES:
            if t not in self.a.topology:continue
            hist=index[(index.topology==t)&index.stage.isin(['3A','3B','pre4'])]
            if all(s in self.a.stage for s in ('3A','3B','pre4')) and hist.ac_valid.sum()!=EXPECTED_HIST[t]:self.issue(t,'history',self.root,'NOT_VERIFIED',f'historical AC count differs from expected {EXPECTED_HIST[t]}: {hist.ac_valid.sum()}')
    def duplicates(self,index):
        index['duplicate_group']=assign_duplicate_groups(index)
        for col,kind in [('parameter_exact_key','parameter_exact_float64'),('parameter_13g_key','parameter_13_significant_digits'),('response_exact_key','complex_response_exact')]:
            groups=index[index[col].ne('')].groupby(col,sort=False); summary=defaultdict(lambda:[0,0]);
            for key,sub in groups:
                if len(sub)<2:continue
                ts=sorted(set(sub.topology)); stages=sorted(set(sub.stage)); category='cross_topology' if len(ts)>1 else 'within_'+stages[0] if len(stages)==1 else 'cross_stage'
                same_response=sub.response_exact_key.nunique()==1 and sub.response_exact_key.iloc[0]!=''; same_param=sub.parameter_exact_key.nunique()==1 and sub.parameter_exact_key.iloc[0]!=''
                k=(';'.join(ts),';'.join(stages),category,same_param,same_response);summary[k][0]+=1;summary[k][1]+=len(sub)
                for row in sub[['uid','topology','stage','sample_id','source','npz_row','duplicate_group','parameter_exact_key','response_exact_key']].to_dict('records'):self.add('duplicate_sample_details',kind=kind,category=category,matched_key=key,group_size=len(sub),same_parameter=same_param,same_response=same_response,**row)
            for (ts,ss,cat,sp,sr),(ng,nr) in summary.items():self.add('duplicate_summary',kind=kind,topologies=ts,stages=ss,category=cat,groups=ng,records=nr,same_parameter=sp,same_response=sr)
            if not summary:self.add('duplicate_summary',kind=kind,category='none',groups=0,records=0)
        # Same-parameter unequal responses can reflect numerical precision/configuration or real errors.
        # Read original rows only for those groups; no N^2 global approximate matching.
        cache={}
        def response(row):
            p=Path(row.source)/'ac_response.npz'
            if p not in cache:
                if len(cache)>=2:cache.clear()
                with np.load(p,allow_pickle=False) as z:cache[p]=(z['H_real'],z['H_imag'])
            r,i=cache[p];return r[int(row.npz_row)].astype(float)+1j*i[int(row.npz_row)].astype(float)
        for _,sub in index[index.parameter_exact_key.ne('')].groupby('parameter_exact_key',sort=False):
            if len(sub)<2 or sub.response_exact_key.nunique()<2:continue
            ref=sub.iloc[0]; h=response(ref)
            for _,row in sub.iloc[1:].iterrows():
                other=response(row)
                if h.shape!=other.shape:continue
                absdiff=np.abs(h-other); close=bool(np.allclose(h,other,rtol=self.a.duplicate_rtol,atol=self.a.duplicate_atol));self.add('duplicate_sample_details',kind='same_parameter_response_comparison',category='near_numeric' if close else 'different_response_review',uid=row.uid,reference_uid=ref.uid,topology=row.topology,stage=row.stage,sample_id=row.sample_id,duplicate_group=row.duplicate_group,max_complex_abs_error=float(np.max(absdiff)),complex_rmse=float(np.sqrt(np.mean(absdiff**2))))
                if not close:self.issue(row.topology,row.stage,row.source,'PASS_WITH_WARNINGS','same exact parameters, response differs beyond configured numeric tolerance; review config and lineage')
        # Strict numerical near-duplicates across all topologies and all stages.
        # Necessary condition on |H(f0)| ensures no pair satisfying the symmetric
        # pointwise criterion is missed; additional 4 anchors prune candidates.
        near_counts=defaultdict(int)
        if 'grid_key' in index:
            for _,sub in index[index.response_exact_key.ne('')].groupby('grid_key'):
                A=np.column_stack([sub[f'anchor_r{j}'].to_numpy()+1j*sub[f'anchor_i{j}'].to_numpy() for j in range(5)])
                order=np.argsort(np.abs(A[:,0])); A=A[order]; rows=sub.iloc[order].reset_index(drop=True); x=np.abs(A[:,0]); rt=self.a.duplicate_rtol; at=self.a.duplicate_atol
                for i in range(len(x)):
                    hi=np.searchsorted(x,(x[i]+at)/(1-rt),side='right')
                    if hi<=i+1:continue
                    B=A[i+1:hi]; lim=at+rt*np.maximum(np.abs(B),np.abs(A[i])); keep=np.flatnonzero((np.abs(B-A[i])<=lim).all(1))+i+1
                    for j in keep:
                        a=rows.iloc[i]; b=rows.iloc[j]
                        if a.response_exact_key==b.response_exact_key:continue
                        h=response(a); z=response(b)
                        if not np.all(np.abs(h-z)<=at+rt*np.maximum(np.abs(h),np.abs(z))):continue
                        kind='cross_topology' if a.topology!=b.topology else 'within_topology'
                        near_counts[kind]+=1
                        self.add('duplicate_sample_details',kind='strict_numeric_near_response',category=kind,uid=a.uid,reference_uid=b.uid,topology=a.topology,stage=a.stage,sample_id=a.sample_id,duplicate_group=a.duplicate_group,max_complex_abs_error=float(np.max(np.abs(h-z))),complex_rmse=float(np.sqrt(np.mean(np.abs(h-z)**2))))
        for kind in ('cross_topology','within_topology'): self.add('duplicate_summary',kind='strict_numeric_near_response',category=kind,pairs=near_counts[kind])
        # Historical scans should additionally be grouped by reference/sweep lineage before ML split.
        index['lineage_group']=np.where(index.stage.isin(['3B','pre4']),index.source,'')
        return index
    def source_evidence(self):
        # Save actual source locations and matched lines, not guessed source values.
        stems={'SD-CTLE':'sd_ctle','CTLE-IND':'ctle_ind','CTLE-RC':'ctle_rc','CTLE-Path':'ctle_path'}
        for t in self.a.topology:
            for s in ('4A','4B'):
                if s not in self.a.stage:continue
                stem=stems[t]+'_stage'+s.lower(); paths=[]
                for ext in ('.py','.ocn'):
                    matches=list((self.root/'script').rglob(stem+ext)) if (self.root/'script').exists() else []
                    if (self.root/(stem+ext)).is_file():matches.append(self.root/(stem+ext))
                    if not matches:self.issue(t,s,self.root,'NOT_VERIFIED',f'actual {stem+ext} not found locally');continue
                    paths.extend(matches)
                paths.extend((self.root/'script').glob(stem+'*.json'))
                for p in paths:
                    self.manifest(p,t,s)
                    txt=p.read_text(encoding='utf-8',errors='replace')
                    for j,line in enumerate(txt.splitlines(),1):
                        if re.search(r'savez|H_real|H_imag|ctlePorts|numeric_op_ok|numeric_op_pass|def merge|frequency.npy|response_definition|out_p|out_n|in_p|in_n|spectre|load\(',line,re.I):
                            self.add('source_code_evidence',topology=t,stage=s,path=self.path(p),line=j,text=line[:1500])
    def run(self):
        sources,issues=discover(self.root,self.a.topology,self.a.stage)
        for t,s,p,m in issues:self.issue(t,s,p,'FAIL',m)
        for source in sources:
            try:self.block(load_block(source))
            except Exception as e:
                self.issue(source.topology,source.stage,source.data,'FAIL',f'{type(e).__name__}: {e}');self.add('invalid_sample_details',topology=source.topology,stage=source.stage,source=self.path(source.data),level='FAIL',reason=str(e));traceback.print_exc()
        index=pd.concat(self.indices,ignore_index=True) if self.indices else pd.DataFrame(columns=['uid','topology','stage','sample_id','ac_valid','numeric_op_pass','parameter_exact_key','parameter_13g_key','response_exact_key','source','data_quality'])
        try:self.stage_checks(index)
        except Exception as e:self.issue('ALL','ALL',self.root,'FAIL',f'stage checks failed: {e}');traceback.print_exc()
        try:index=self.duplicates(index)
        except Exception as e:self.issue('ALL','ALL',self.root,'FAIL',f'duplicate checks failed: {e}');traceback.print_exc()
        self.source_evidence()
        # Stage-wide blockers and unknowns propagate to the index; no silent acceptance.
        for r in self.rows['issues']:
            sel=((index.topology==r['topology']) if r['topology']!='ALL' else True)&((index.stage==r['stage']) if r['stage'] not in ('ALL','history') else (index.stage.isin(['3A','3B','pre4']) if r['stage']=='history' else True))
            if r['level']=='FAIL':index.loc[sel,'data_quality']='FAIL'
            elif r['level']=='NOT_VERIFIED':index.loc[sel&index.data_quality.ne('FAIL'),'data_quality']='NOT_VERIFIED'
            elif r['level']=='PASS_WITH_WARNINGS':index.loc[sel&index.data_quality.eq('PASS'),'data_quality']='PASS_WITH_WARNINGS'
        # UID is relative to dataset/setup; absolute source locator is kept for local file access.
        index['source_relative']=index.source.map(self.path)
        for name,rows in self.rows.items():
            if name=='dataset_index':continue
            df=pd.DataFrame(rows)
            if df.empty:df=pd.DataFrame(columns=['status']);df.to_csv(self.out/(name+'.csv'),index=False,encoding='utf-8-sig')
            else:df.to_csv(self.out/(name+'.csv'),index=False,encoding='utf-8-sig')
        index.drop(columns=[k for k in index if k.startswith('anchor_')],errors='ignore').to_csv(self.out/'dataset_index.csv',index=False,encoding='utf-8-sig')
        status=max((r['level'] for r in self.rows['issues']),key=lambda x:LEVEL[x],default='PASS')
        def summarize(t,stages):
            d=index[(index.topology==t)&index.stage.isin(stages)]; r=[x for x in self.rows['data_integrity_summary'] if x['topology']==t and x['stage'] in stages]; relevant=[x for x in self.rows['issues'] if x['topology'] in (t,'ALL') and (x['stage'] in stages or x['stage']=='ALL' or (x['stage']=='history' and '3A' in stages))]
            def total(k):
                vals=[x.get(k) for x in r]; return sum(vals) if vals and all(x is not None for x in vals) else None
            return dict(npz_rows=len(d),attempted=total('attempted_count'),spectre_success=total('spectre_completed_count'),ac_valid=int(d.ac_valid.sum()),op_complete_declared=total('op_data_complete_count'),op_complete_measured=total('op_complete_measured'),numeric_op_pass_ac=int(d.numeric_op_pass.eq(True).sum()),numeric_op_unknown_ac=int(d.numeric_op_pass.isna().sum()),status=max((x['level'] for x in relevant),key=lambda x:LEVEL[x],default='PASS' if len(d) else 'NOT_VERIFIED'),issues=len(relevant))
        result={t:{k:summarize(t,st) for k,st in [('3A',['3A']),('3B',['3B']),('pre4',['pre4']),('history',['3A','3B','pre4']),('4A',['4A']),('4B',['4B']),('4AB',['4A','4B']),('all',['3A','3B','pre4','4A','4B'])]} for t in self.a.topology}
        try:commit=subprocess.check_output(['git','-C',str(self.root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        except Exception:commit=None
        summary=dict(version=VERSION,created_utc=datetime.now(timezone.utc).isoformat(),project=str(self.root),git_commit=commit,python=sys.version,numpy=np.__version__,pandas=pd.__version__,platform=platform.platform(),code_sha256={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('ctle_dataset_loader.py'))},settings=vars(self.a),status=status,formal_status=max((result[t]['4AB']['status'] for t in result),key=lambda x:LEVEL[x]),counts=result,total_npz_rows=len(index),total_ac_valid=int(index.ac_valid.sum()),issue_counts=pd.Series([r['level'] for r in self.rows['issues']],dtype=str).value_counts().to_dict(),duplicates=self.rows['duplicate_summary'],limitations=['Magnitude and phase are usually derived; no independent stored array implies no independent pointwise verification.','Retained summary hashes and ID/metric checks are not an independent replay of Spectre.','Strict numerical near duplicates are screened on five anchors and checked on the entire grid; broader approximate response redundancy, lineage-aware neighbor groups and ML splits are Step 2.','Historic numeric OP flags are reconstructed, not assumed equivalent.','Physical polarity and PDK reliability require source/schematic review.'],next_actions=[r for r in self.rows['issues'] if r['level'] in ('FAIL','NOT_VERIFIED')])
        (self.out/'validation_summary.json').write_text(json.dumps(plain(summary),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
        report=['# CTLE Stage 4A+B engineering validation (automated preliminary report)','',f'Overall: **{status}**; formal only: **{summary["formal_status"]}**.','', '| Topology | History AC | 4A AC | 4B AC | 4AB OP pass (AC subset) | 4AB status |','|---|---:|---:|---:|---:|---|']
        for t,r in result.items():report.append(f'| {t} | {r["history"]["ac_valid"]} | {r["4A"]["ac_valid"]} | {r["4B"]["ac_valid"]} | {r["4AB"]["numeric_op_pass_ac"]} | {r["4AB"]["status"]} |')
        report+=['','## Limitations']+['- '+x for x in summary['limitations']]+['','## Issues']+[f'- {r["level"]}: {r["topology"]} {r["stage"]}: {r["message"]}' for r in self.rows['issues']]
        (self.out/'validation_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        # Compact upload: no NPZ, no complete index, no source files.
        compact=['validation_summary.json','validation_report.md','data_integrity_summary.csv','simulation_config_comparison.csv','frequency_axis_check.csv','response_consistency_summary.csv','parameter_validation.csv','op_validation_summary.csv','duplicate_summary.csv','batch_validation.csv','issues.csv']
        with zipfile.ZipFile(self.out/'validation_upload.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
            for name in compact:z.write(self.out/name,name)
            for name in ('invalid_sample_details.csv','duplicate_sample_details.csv'):
                p=self.out/name
                if p.stat().st_size<=2_000_000:z.write(p,name)
        print(f'Finished: {status}; results: {self.out}\nUpload: {self.out/"validation_upload.zip"}',flush=True)
        return 2 if status=='FAIL' else 0

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default=str(Path(__file__).resolve().parent));p.add_argument('--output');p.add_argument('--topology',nargs='+',choices=TOPOLOGIES,default=list(TOPOLOGIES));p.add_argument('--stage',nargs='+',choices=['3A','3B','pre4','4A','4B'],default=['3A','3B','pre4','4A','4B']);p.add_argument('--frequency-rtol',type=float,default=1e-8);p.add_argument('--mag-tol',type=float,default=1e-5);p.add_argument('--phase-tol',type=float,default=1e-4);p.add_argument('--param-rtol',type=float,default=1e-12);p.add_argument('--duplicate-rtol',type=float,default=1e-8);p.add_argument('--duplicate-atol',type=float,default=1e-12);a=p.parse_args()
    for k in ('frequency_rtol','mag_tol','phase_tol','param_rtol','duplicate_rtol','duplicate_atol'):
        if not np.isfinite(getattr(a,k)) or getattr(a,k)<=0:p.error(k+' must be finite and positive')
    if a.duplicate_rtol>=1:p.error('duplicate-rtol must be less than 1')
    return Audit(a).run()

if __name__=='__main__':sys.exit(main())
