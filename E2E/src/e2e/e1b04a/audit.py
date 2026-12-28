"""Read-only provenance and SI mapping checks."""
from .common import *
import re

def audit():
    inputs={}
    def pin(p,h=None):
        must(p.is_file() and p.stat().st_size>0,'missing input '+str(p))
        with p.open('rb') as f:must(not f.read(100).startswith(b'version https://git-lfs'),str(p))
        if h:check(p,h)
        inputs[p.relative_to(ROOT.parent).as_posix()]=sha(p)
    pin(OLD/'checksums.sha256',C['prior_sha'])
    verify(OLD)
    prior=read(OLD/'experiment_manifest.json')
    for path,h in prior['pinned'].items():pin(ROOT/path,h)
    for s in prior['stages'].values():
        for k,h in s['signatures'].items():pin(SRC3/k,h)
    for k,h in read(OLD/'inputs.json').items():
        if any(v in k for v in (T+'/', 'MC-CPLX-01/src','model_registry','model_c/v1/','demo-Fitting/models/')):pin(ROOT.parent/k,h)
    for name in ['design.json','dataset.csv','op_data.csv','mos_op.csv','ac_response.npz','template.scs','values.yaml','graph.json']:pin(DB/name)
    e=read(OLD/'model_registry.json')[T]
    must(e==read(D2/'model_registry.json')[T] and (e['version'],e['architecture'],e['run_id'],e['epoch'],e['n'])==('V2','C6',C['model'],3,91),'registry')
    pin(REG,e['registry'])
    reg=read(REG)[C['model']]
    must(reg['coefficient_hash']==e['sha256']==C['coef'] and reg['parameter_order']==ORDER,'V2 identity')
    pin(REG.parent/reg['file'],C['coef'])
    pin(D2/T/'coefficients.json',C['coef'])
    pin(DB/'ac_response.npz',reg['data_hash'])
    pin(I/'inverse_step_c3b.py',C['driver_sha'])
    pin(I/'inverse_step_c3b_candidates.json',C['manifest_sha'])
    prod=production()
    for k,h in prod['scripts'].items():pin(I/k,h)
    for k,h in prod['reference'].items():pin(REF/k,h)
    for k in ('parameters','sampling_manifest','validation','response_metrics','mos_op','circuit_op'):pin(REF/'data'/(k+'.csv'))
    for name in ['generate','validate','evaluate']:pin(MC.parents[1]/'inverse/step_c3b'/(name+'.py'))
    for label,top in [('step_c3b',HIST),('step4a3',GNN)]:
        pin(top/'identity.json');pin(top/'summary.json')
        ident=read(top/'identity.json')
        hist=read(top/'summary.json')
        pin(I/('inverse_'+label+'.py'),ident['driver'])
        pin(I/('inverse_'+label+'_candidates.json'),ident['manifest_sha256'])
        for name in ['run_ctle_ind_inverse_'+label+'.sh','recover_'+label+'_psf.sh']:pin(I/name)
        must(hist['topology']==T and hist['technical_failed']==0 and ident['reference']==prod['reference'],'historical topology')
        for k,h in hist['data_sha256'].items():pin(top/'data'/k,h)
    for k in ['resume_step_c3b.py','resume_step_c3b.sh']:pin(I/k)
    topo=read(REF/'topology.json')
    must(ORDER==e['order']==prod['order']==[p['field'] for p in SPEC] and e['si_units']==[p['unit'] for p in SPEC],'SI order')
    for a,b in zip(SPEC,topo['parameters']):
        for k in ('field','netlist','min','max','step'):must(a.get(k)==b.get(k),'domain '+k)
    fixed={k:float(v) for k,v in (p.split(':') for p in (DB/'values.yaml').read_text().splitlines())}
    must(DES['fixed']==fixed==dict(Vdd=.9,Vdc=.5,Vin=.5,CL=40e-15),'fixed')
    must(DES['ports']==read(DB/'graph.json')['ports']==topo['ports']==dict(in_p='net3',in_n='net4',out_p='Vout+',out_n='Vout-'),'polarity')
    def tokens(p):return re.sub(r'\\\r?\n','',re.sub('//[^\n]*','',p.read_text())).split()
    must(tokens(DB/'template.scs')==tokens(REF/'template.scs'),'netlist tokens')
    db=csv(DB/'dataset.csv');op=csv(DB/'op_data.csv');mos=csv(DB/'mos_op.csv')
    with np.load(DB/'ac_response.npz',allow_pickle=False) as a:
        f=a['frequency'];h=a['H_real']+1j*a['H_imag']
        must(h.shape==(5000,1201) and np.isfinite(h).all() and np.allclose(f,np.geomspace(1e5,1e11,1201),rtol=1e-10,atol=0),'AC')
        must(np.array_equal(a['sample_ids'],db.uid) and db.uid.nunique()==5000,'AC UID')
        np.testing.assert_allclose(20*np.log10(abs(h)),a['magnitude_db'],atol=1e-7)
        must(abs(np.angle(h*np.exp(-1j*np.deg2rad(a['phase_deg'])))).max()<1e-7,'phase')
    must(len(op)==op.uid.nunique()==5000 and set(op.uid)==set(db.uid) and len(mos)==10000 and mos.groupby('uid').device_name.apply(set).eq({'M2','M3'}).all(),'OP')
    np.testing.assert_allclose(db.power_w,op.set_index('uid').loc[db.uid].p_vdd_w,atol=0,rtol=1e-12)
    a=csv(OLD/'designs.csv').query('topology==@T')
    must(len(a)==a.uid.nunique()==500 and a.numeric_op_pass.sum()==340 and set(a.stage)=={'4A','4B'} and set(a.split)=={'test'},'pool')
    rows=db.set_index('uid').loc[a.uid]
    for k in ('numeric_op_pass','sample_id','sampling_group','stage'):must(np.array_equal(rows[k],a[k]),k)
    np.testing.assert_allclose(rows[ORDER],a[ORDER],rtol=1e-12,atol=0)
    for p in [CFG,DOC/'protocol.md']:pin(p)
    return inputs
def audit_report(n):
    return f"""# E1-B-04A 输入审计

核对 {n} 个文件签名与 E1-B-03 复核清单。IND C6 V2 A4 s42 epoch 3，完整系数 SHA256 为 {C['coef']}。二进制 AC 5000×1201，复数、相位、幅度、网格和 UID 核验通过。历史 500 个开发测试点，340 个 OP Pass。无 4C 盲测。参数身份取原始 dataset.csv 全精度 SI 值，历史表的序列化误差只按 1e−12 相对量核对。

C3B 与 Step 4A.3 已有 IND 输出及脚本签名通过。历史 C3B 的 design 文件字节摘要与当前 design.json 不同，七项字段、映射、单位、上下界及步进按 Stage 4B 和当前设计逐一交叉核对。历史 C3B 预测系数不用于本轮。两份网表在注释、折行及空白处不同，规整后的全部可执行标记相同。电路以固定 Stage 4B 参考和 C3B 非参数部分签名为准。

无阻塞性本地缺失。PDK 及 Cadence 许可、工具链、Linux 文件系统、实际网表执行和 PSF 读取均等待用户本地验证。离线仅复用旧解析器的临时占位 include 检查，最终渲染回原 top_tt 路径。实际执行必须通过原 PDK 签名。
"""
