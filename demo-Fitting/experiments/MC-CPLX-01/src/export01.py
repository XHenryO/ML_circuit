from stats01 import *
def seal(folder):
    items=sorted(p for p in folder.rglob('*') if p.is_file() and p!=folder/'checksums.sha256')
    (folder/'checksums.sha256').write_text(''.join(sha(p)+'  '+p.relative_to(folder).as_posix()+'\n' for p in items),'utf8')
def export(R,Q):
    m=read(R/'frozen.json');a=read(R/'audit.json')
    root=ROOT/'models/V2'
    path=root/'registry.json'
    registry=read(path) if path.exists() else {}
    s=csv(R/'training_summary.csv')
    st=csv(Q/'stability_summary.csv').query("scope=='All'")
    grad=csv(Q/'gradient_validation.csv')
    contracts="""# MC-CPLX-01 模型接口

从 MC-CPLX-01 根目录使用 Python。V1 与 V2 始终显式指定，不自动寻找最新模型。以下 run_id 从本次注册表读取。

~~~python
from src.api import load_model
import json, pathlib, torch
registry = pathlib.Path('models/V2/registry.json')
t = 'CTLE-IND'
run_id = '"""+m['chosen']['CTLE-IND']['run_id']+"""'
v1 = load_model(t, 'V1', 'original')
v2 = load_model(t, 'V2', run_id, registry)
x = torch.tensor([[1e-6,80e-9,250.,300.,80e-15,5e-4,1e-9]], dtype=torch.float64, requires_grad=True)
pred = v2(x,[1e5,28e9,1e11])
dx = torch.autograd.grad(pred['H_real'].sum(), x)
~~~

在仅保留四个候选的复核副本中将 registry 指向 selected_models/registry.json。依赖同一仓库 demo-Fitting/models 的未修改 V1 方程及 src/api.py。若仅需复算审核包统计，无需加载模型。

- 输入顺序与单位见 input_schema.json。支持 [D] 或 [B,D]，全部 SI，频率为一维 Hz 数组。V1 注册表键为电路拓扑，模型固定为 SD C8、其他 C6。验证域为历史 100 kHz–100 GHz 及 design.json 采样区域，调用者自行约束新设计的域和工作点。
- 返回 [B,F] 的 H_complex、H_real、H_imag、magnitude_db、phase_deg（主值）。H=(Vout+−Vout−)/(net3−net4)，使用 s=j2πf，角频率 rad/s。实数 float64，复数 complex128。电路输入为 CUDA 张量时同设备推理。无需真实 OP 和参考响应。
- numerator_coefficients 与 denominator_coefficients 按 s 升幂，完整分母已包含时间常数 tau（秒），base_denominator 未包含它。SD 分子/完整分母长度 3/4，其余 4/5。若外部库要求降幂请反转。建议归一化频率、复核状态空间条件数和频响一致性后再级联。长记忆需专查。未修改 M3。
- 实验候选并未替换原有默认模型。哈希校验覆盖系数和模型方程文件。模型目录必须与可信注册表匹配。
"""
    (Q/'model_contract.md').write_text(contracts,'utf8')
    selected={};logs=[];changes=[];devices=[];reloaded=[]
    for t in REG:
        b,x,f,_,_=load(t)
        design=read(D/t/'design.json')
        X=T.tensor(x)
        def vals(p):
            if t=='SD-CTLE':
                g,d,a,b,c,_,o,h,tr=M.sd.devices(X,p,'C8')
                return [g,d,a,b,c,h,tr,o,M.sd.tau(X,p)]
            main,aux=M.three.parts(X,p,6)
            return main+([] if aux is None else aux)
        before=vals(v1(t))
        for row in s[s.topology==t].itertuples():
            rid=row.run_id
            g=row.group
            folder=root/t/rid
            folder.mkdir(parents=True,exist_ok=True)
            src=R/t/g/f'seed{row.seed}'
            ent=m['runs'][rid]
            for key,h in [('best_validation.json','sha'),('last.json','last_hash'),('training_history.csv','history')]:
                assert sha(src/key)==ent[h]
            best=read(src/'best_validation.json')
            assert best['theta']==read(src/'state.json')['checkpoints'][row.epoch]
            p=T.tensor(best['theta'],dtype=T.float64)
            dest=folder/'coefficients.json'
            shutil.copyfile(src/'best_validation.json',dest)
            for k in ['resolved_config.json','training_history.csv']:
                shutil.copyfile(src/k,folder/k)
            dst=Q/'histories'/t
            dst.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src/'training_history.csv',dst/(rid+'.csv'))
            val={k[4:]:v for k,v in row._asdict().items() if k.startswith('val_')}
            stability=st[(st.topology==t)&(st.group==g)].iloc[0].to_dict()
            gg=grad[(grad.topology==t)&(grad.group==g)]
            chk=dict(n=len(gg),max_error=gg.scaled_error.max(),max_abs_gradient=gg.auto.abs().max(),passed=bool(gg.scaled_error.max()<1e-4))
            assert chk['passed']
            recommended=m['chosen'][t]['run_id']==rid
            status='validation_nominee' if recommended and m['chosen'][t]['recommend'] and stability['stable']==5000 else 'research'
            meta=dict(topology=t,architecture_version=REG[t]['model'],experiment_id=C['experiment'],run_id=rid,loss_group=g,seed=row.seed,best_epoch=row.epoch,coefficient_count=len(p),coefficient_hash=sha(dest),parameter_order=REG[t]['order'],original_model_hash=REG[t]['sha256'],engine_hash={k:sha(BASE/k) for k in ['sd.py','three.py','__init__.py','model_registry.json']},data_hash=a['files'][f'demo/dataset/{t}/ac_response.npz'],validation_metrics=val,stability_status=stability['stable']==5000,status=status,role='restricted low-frequency review' if t=='CTLE-Path' else 'AC only',file=dest.relative_to(root).as_posix())
            if rid in registry:assert registry[rid]==meta
            registry[rid]=meta
            for k,obj in [('validation_metrics',val),('model_metadata',meta),('stability_check',stability),('gradient_check',chk),('input_schema',dict(order=REG[t]['order'],parameters=design['parameters'],sampling=design['sampling'],fixed=design['fixed']))]:save(folder/(k+'.json'),obj)
            shutil.copyfile(Q/'model_contract.md',folder/'model_contract.md')
            seal(folder)
            if recommended:
                short=Q/'selected_models'/t
                shutil.copytree(folder,short,dirs_exist_ok=True)
                selected[rid]=dict(meta,file=t+'/coefficients.json')
            for j,(old,new) in enumerate(zip(v1(t).numpy(),p.numpy())):changes.append(dict(run_id=rid,topology=t,group=g,seed=row.seed,index=j,delta=new-old,abs_delta=abs(new-old)))
            for j,(old,new) in enumerate(zip(before,vals(p))):
                if not old.abs().max():continue
                ratio=(new/old).numpy()
                devices.append(dict(topology=t,group=g,seed=row.seed,branch='main' if j<9 else 'aux',field=['gm','gds','gs','gd','db','ground','transfer','out','tau'][j%9],median_ratio=np.median(ratio),p05=np.quantile(ratio,.05),p95=np.quantile(ratio,.95)))
            logs.append({k:v for k,v in meta.items() if k not in ['engine_hash','validation_metrics','parameter_order']})
        # Run the public loader on all new artifacts before publishing the shared index.
        staging=root/(R.name+'.json')
        atomic(staging,registry)
        a1=load_model(t,'V1','original')
        small=T.tensor(x[::701])
        f0=T.tensor(f)
        for row in s[s.topology==t].itertuples():
            rid=row.run_id
            fn=load_model(t,'V2',rid,staging)
            output=fn(small,f0)['H_complex']
            p=T.tensor(read(R/m['runs'][rid]['file'])['theta'],dtype=T.float64)
            direct=evaluate(t,small,f0,p)['H_complex']
            one=T.cat([fn(z,f0)['H_complex'] for z in small])
            err=float(abs(output-direct).max());batch=float(abs(one-output).max())
            assert err<1e-11 and batch<1e-11
            other=next(k for k in REG if k!=t)
            entry=registry[rid]
            raw=(root/entry['file']).read_bytes()
            for k,obj,data in [(other,entry,raw),(t,entry,raw+b' '),(t,dict(entry,coefficient_hash='x'),raw)]:
                try:decode(k,obj,data)
                except ValueError:pass
                else:raise AssertionError('negative identity test')
            assert (a1(small,f0)['H_complex']-e1.predict_complex(t,small,f0)['H_complex']).abs().max()<1e-11
            reloaded.append(dict(run_id=rid,reload_diff=err,batch_diff=batch,negative_tests=3,coexist=True))
    atomic(path,registry)
    atomic(Q/'selected_models/registry.json',selected)
    for rid,entry in selected.items():load_model(entry['topology'],'V2',rid,Q/'selected_models/registry.json')
    for name,rows in [('experiment_registry',logs),('parameter_changes',changes),('device_changes',devices),('reload',reloaded)]:table(Q/(name+'.csv'),rows)
    print('export and reload PASS',len(logs),flush=True)
