from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
def read(p):return json.loads(p.read_text('utf-8'))
def write(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)),encoding='utf8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
C=read(ROOT/'configs/e1b02/formal.json')
R=ROOT.parent/C['source']
DATA=ROOT.parent/'demo/dataset'
DEP=ROOT/'dependencies/model_c/v1'
DOC=ROOT/'docs/e1b02'
V=C['model_version']
def check(p,h):
    if not p.is_file() or sha(p)!=h:raise ValueError(f'missing or incorrect signature {p}')
def pinned():
    check(R/'measurement.json',C['measurement_sha256'])
    return read(R/'measurement.json')
def validate_copy():
    for f,h in pinned()['files'].items():
        if f.startswith('demo-Fitting/models/'):check(DEP/Path(f).relative_to('demo-Fitting/models'),h)
def load(t):
    folder=R/t
    a=pd.read_csv(folder/'samples.csv',float_precision='round_trip')
    with np.load(folder/'coefficients.npz') as z:
        assert np.array_equal(z['uid'],a.uid)
        return a,{k:z[k] for k in z.files if k!='uid'}
def ac_data(t):
    with np.load(DATA/t/'ac_response.npz') as z:
        return z['frequency'],z['H_real']+1j*z['H_imag'],z['sample_ids']
def audit():
    m=pinned()
    files={}
    for path,h in m['files'].items():
        if path.startswith('demo-Fitting/models/'):
            copy=DEP/Path(path).relative_to('demo-Fitting/models')
            if not copy.exists():
                src=ROOT.parent/path
                check(src,h)
                copy.parent.mkdir(exist_ok=True,parents=True)
                with copy.open('xb') as out:out.write(src.read_bytes())
                copy.chmod(0o444)
            check(copy,h)
        elif path.startswith('demo/dataset/'):check(ROOT.parent/path,h)
        else:continue
        files[path]=h
    for f in ['src/response.py','src/stability.py']:
        check(R.parents[1]/f,m['source'][f])
        files[f]=m['source'][f]
    for path,h in m['outputs'].items():
        if Path(path).name in ['coefficients.npz','samples.csv','roots.csv']:
            check(R/path,h)
            files[C['source']+'/'+path]=h
    idx=pd.read_csv(DATA/'sample_index.csv')
    sp=pd.read_csv(DATA/'splits.csv')
    assert len(idx)==len(sp)==idx.uid.nunique()==sp.uid.nunique()==20000
    sp=sp.set_index('uid').loc[idx.uid].reset_index()
    assert idx.equals(sp[idx.columns])
    reg=read(DEP/'model_registry.json')
    assert reg==m['registry']
    lines=['# E1-B-02 输入核查','',V,'','上游 '+C['source']+'，签名 '+C['measurement_sha256']+'。逐文件 SHA256 见 sources.json。E2E 独立冻结副本按该签名链逐一核验。','',
        '|拓扑|版本|输入/系数/阶数|全部|OP通过|开发测试OP通过|困难|DC极性 +/−|','|---|---|---|---|---|---|---|---|']
    for t,g in reg.items():
        a,z=load(t)
        u=a.uid
        f,h,ids=ac_data(t)
        raw=pd.read_csv(DATA/t/'dataset.csv',float_precision='round_trip')
        op=pd.read_csv(DATA/t/'op_data.csv')
        root=pd.read_csv(R/t/'roots.csv')
        sub=sp[sp.topology==t].sort_values('merged_row')
        for table in [raw,op,root,sub]:
            assert np.array_equal(table.uid,u)
        for k in ['sample_id','topology','stage','numeric_op_pass','source','npz_row','merged_row']:
            assert np.array_equal(sub[k],raw[k]),k
            if k in a:assert np.array_equal(sub[k],a[k])
        assert np.array_equal(sub.split,a.split) and np.array_equal(ids,u)
        assert a.split.value_counts().to_dict()==dict(train=4000,val=500,test=500)
        assert raw[g['order']].gt(0).all().all() and np.allclose(raw[g['order']],a[g['order']],rtol=1e-11,atol=0)
        assert np.allclose(f,np.geomspace(1e5,1e11,1201)) and h.shape==(5000,1201) and np.isfinite(h).all()
        assert np.array_equal(a.topology,np.full(len(a),t)) and np.all(np.sign(z['n'][:,0]/z['full_d'][:,0])==np.sign(h[:,0].real))
        assert z['full_d'].shape==(5000,4 if t=='SD-CTLE' else 5)
        p=(h[:,0].real>0).sum()
        lines.append(f"|{t}|{g['model']}|{len(g['order'])}/{g['count']}/{z['full_d'].shape[1]-1}|5000|{a.numeric_op_pass.sum()}|{a.numeric_op_pass[a.split=='test'].sum()}|{(a.difficulty=='Difficult').sum()}|{p}/{5000-p}|")
        print(lines[-1],flush=True)
    lines+=['','原始 ctle-2.5.1 4A/4B 合并包可读，无 LFS 指针。每拓扑 train/val/test 为 4000/500/500。完整 UID、来源、行、样本、SI 参数、OP、划分、频率与频响、系数、根表已交叉核查。沿用历史 Numeric OP 和难度，无缺文件。实部虚部均有限，100 kHz–100 GHz 对数 1201 点。保留物理极性，full_d 已含 τ。模型注册表给出 SI 输入顺序。带外极点仅有模型意义。']
    for t,g in reg.items():lines+=['',t+' · '+', '.join(g['order'])+' · '+g['sha256']]
    (DOC/'input_audit.md').write_text('\n'.join(lines),'utf8')
    write(DOC/'sources.json',files)
if __name__=='__main__':audit()

