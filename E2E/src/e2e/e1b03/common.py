import hashlib,json,sys,shutil,time,os,platform,subprocess,psutil,uuid
from datetime import datetime,timezone
from ..physical.audit import *
from ..physical.store import verify,seal
from ..physical.benchmark import locked_inputs
from ..physical.base import tf,system,periodic,ac,err
cfg=ROOT/'configs/e1b03/formal.json'
K=read(cfg)
A=ROOT/'review/e1b02a'/K['oldA']
B=ROOT/'review/e1b02b'/K['oldB']
MC=ROOT.parent/'demo-Fitting/experiments/MC-CPLX-01'
V2=MC/'review'/K['model']
REG=V2/'selected_models/registry.json'
D2=ROOT/'dependencies/model_c/v2'/K['model']
DOC3=ROOT/'docs/e1b03'
SRC=Path(__file__).parent
def now():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
def save(df,p):
    p.parent.mkdir(parents=True,exist_ok=True)
    if not isinstance(df,pd.DataFrame):df=pd.DataFrame(df)
    df.to_csv(p,index=False,float_format='%.16g')
def csv(p,**kw):return pd.read_csv(p,float_precision='round_trip',**kw)
def designs():return csv(B/'designs.csv')
def limit(t):
    d=read(DATA/t/'design.json')
    return np.array([[r['min'],r['max']] for r in d['parameters']]).T
def key(v):return hashlib.sha256(json.dumps(v,sort_keys=True).encode()).hexdigest()
def model(t):return read(D2/'model_registry.json')[t]
def audit(out):
    inputs={}
    def pin(file,h):
        check(file,h)
        inputs[file.relative_to(ROOT.parent).as_posix()]=h
    for d,h in zip([A,B,V2],K['old_sha']+[K['mc_sha']]):
        pin(d/'checksums.sha256',h)
        verify(d)
    pin(REG,K['registry'])
    pin(MC/'src/api.py',K['api'])
    m=pinned()
    pin(R/'measurement.json',C['measurement_sha256'])
    validate_copy()
    for f,h in read(B/'sources.json').items():pin((R.parents[1] if f.startswith('src/') else ROOT.parent)/f,h)
    for f,h in m['outputs'].items():
        if Path(f).name in ['coefficients.npz','samples.csv','roots.csv']:pin(R/f,h)
    for f in DEP.rglob('*'):
        if f.is_file() and '__pycache__' not in f.parts:pin(f,sha(f))
    base,manifest=locked_inputs(B,K['baseline'])
    assert len(base)==base.uid.nunique()==2000 and set(base.stage)=={'4A','4B'}
    assert base.numeric_op_pass.sum()==1472 and base.split.eq('test').all()
    assert C==read(B/'formal.json') and K['historical'] and set(K['historical'])<=set(base.sample_id)
    idx=csv(DATA/'sample_index.csv')
    sp=csv(DATA/'splits.csv')
    assert len(idx)==len(sp)==sp.uid.nunique()==idx.uid.nunique()==20000
    assert sp.set_index('uid').loc[idx.uid].reset_index()[idx.columns].equals(idx)
    reg={}
    uid=[]
    lines=['# E1-B-03 只读输入审计','',K['baseline']+' · '+K['model'],'','|拓扑|轮次|全量|测试|测试 OP Pass|历史困难|超出通用参数框的测试设计|','|---|---|---|---|---|---|---|']
    for t,(epoch,prefix,npas) in K['expected'].items():
        rid=K['model']+'_'+t+'_A4_s42'
        ent=read(REG)[rid]
        assert (ent['topology'],ent['best_epoch'],ent['run_id'],ent['seed'],ent['loss_group'])==(t,epoch,rid,42,'A4')
        assert ent['coefficient_hash'].startswith(prefix)
        src=REG.parent/ent['file']
        pin(src,ent['coefficient_hash'])
        for f,h in ent['engine_hash'].items():pin(MC.parents[1]/'models'/f,h)
        sig=ent['coefficient_hash']
        p=read(src)
        order=ent['parameter_order']
        v1=read(DEP/'model_registry.json')[t]
        assert ent['original_model_hash']==v1['sha256'] and ent['architecture_version']==v1['model']
        assert p['run_id']==rid and len(p['theta'])==v1['count']==ent['coefficient_count'] and np.isfinite(p['theta']).all()
        schema=read(DATA/t/'design.json')
        assert order==schema['order']==v1['order']
        dest=D2/t/'coefficients.json'
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            with dest.open('xb') as fo:fo.write(src.read_bytes())
            dest.chmod(0o444)
        pin(dest,sig)
        reg[t]=dict(run_id=rid,sha256=sig,epoch=epoch,version='V2',architecture=v1['model'],order=order,
            si_units=[p['unit'] for p in schema['parameters']],n=v1['count'],origin=ent['file'],registry=K['registry'],engine=ent['engine_hash'])
        a,z=load(t)
        pin(DATA/t/'ac_response.npz',ent['data_hash'])
        f,h,ids=ac_data(t)
        assert h.shape==(5000,1201) and np.isfinite(h).all() and np.allclose(f,np.geomspace(1e5,1e11,1201))
        assert all(np.isfinite(x).all() for x in z.values())
        d=csv(DATA/t/'dataset.csv')
        u=sp[sp.topology==t].sort_values('merged_row')
        assert a.split.value_counts().to_dict()=={'train':4000,'val':500,'test':500}
        for col in ['uid','sample_id','stage','topology','split','numeric_op_pass','sampling_group','source','npz_row','merged_row']:
            for x in [a,d]:
                if col in x:assert np.array_equal(x[col],u[col]),col
        assert np.array_equal(ids,a.uid) and d[order].gt(0).all().all() and not d[order].duplicated().any()
        np.testing.assert_allclose(a[order],d[order],rtol=1e-12,atol=0)
        sub=a[a.split=='test']
        assert sub.numeric_op_pass.sum()==npas
        g=base.set_index('uid').loc[sub.uid]
        for k in ['difficulty','sample_id','numeric_op_pass','topology']:assert np.array_equal(g[k],sub[k])
        np.testing.assert_allclose(g[order],sub[order],atol=0,rtol=1e-12)
        lo,hi=limit(t)
        outside=((g[order].values<lo)|(g[order].values>hi)).any(1)
        lines.append(f"|{t}|{epoch}|5000|500|{npas}|{(sub.difficulty=='Difficult').sum()}|{outside.sum()}|")
        uid.append(u[['uid','sample_id','stage','split','numeric_op_pass','source','npz_row','merged_row']].assign(difficulty=a.difficulty.values))
        del h
    mapping=D2/'model_registry.json'
    if not mapping.exists():write(mapping,reg)
    assert read(mapping)==reg
    pin(mapping,sha(mapping))
    write(out/'model_registry.json',reg)
    write(out/'inputs.json',inputs)
    save(pd.concat(uid),out/'uid_audit.csv')
    lines+=['','全部相符。原始 4A/4B 三分区 4000/500/500，物理参数向量在拓扑内唯一，UID 无交叠。测试沿用历史开发集合，无 4C 或预留盲测。AC 二进制可解码，非 LFS 占位，5000×1201，复数有限，100 kHz–100 GHz。原表不同拓扑的空列和未观测的截止频率不用作参数。RC 扩展采样保留，越出通用框的点不用于双侧局部扰动。','',
    'V1 与 V2 方程签名一致，V2 只从 MC-CPLX-01 指定 run_id 映射。SHA256 逐文件见 inputs.json，SI 输入顺序及单位见 model_registry.json。旧版基准清单、逐文件 SHA、符号流、原始行号、来源与难度均已核对。测试集为历史开发集，不能据此主张全新盲测。']
    (out/'input_audit.md').write_text('\n'.join(lines),'utf8')
    print('\n'.join(lines[:9]),flush=True)

