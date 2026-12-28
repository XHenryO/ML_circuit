from gradient2 import *
import api_v3
def devices(t,X,p):
    if t=='SD-CTLE':
        g,d,a,b,c,_,o,h,tr=M.sd.devices(X,p,'C8')
        return [g,d,a,b,c,h,tr,o,M.sd.tau(X,p)]
    main,aux=M.three.parts(X,p,6)
    return list(main)+([] if aux is None else list(aux))
def export(R):
    Q,V=paths(R)
    V.mkdir(parents=True,exist_ok=True)
    eng=V/'engine';eng.mkdir(exist_ok=True)
    for k in ['__init__.py','sd.py','three.py','model_registry.json']:shutil.copyfile(PROJECT/'models'/k,eng/k)
    source=(PRE/'src/api.py').read_text('utf8')
    fixed=source.split('def decode')[0].replace("BASE=ROOT.parents[1]/'models'","BASE=Path(__file__).resolve().parent/'engine'").replace('_mc01_fixed_equations','_mc02_engine')
    (V/'fixed.py').write_text(fixed,'utf8')
    shutil.copyfile(HOME/'src/api_v3.py',V/'api_v3.py')
    core={a.relative_to(V).as_posix():sha(a) for a in [*eng.glob('*.py'),eng/'model_registry.json',V/'fixed.py',V/'api_v3.py']}
    sel={};logs=[];grad=[];dev=[];theta_diff=[];schema={}
    for t in REG:
        b,x,f,r=dataset(R,t)
        reg=regset(Q,t)
        row=reg[reg.key=='G4_P2'].iloc[0]
        p=theta(R,t,row)
        assert row.qualified
        sub=V/t;sub.mkdir(exist_ok=True)
        path=sub/'coefficients.json'
        save(path,dict(model_id=row.model_id,topology=t,theta=p.tolist()))
        schema[t]=read(ABC/t/'design.json')['parameters']
        key=path.relative_to(V).as_posix()
        sel[row.model_id]=dict(model_id=row.model_id,version='V3',topology=t,group='G4',protocol='P2',run_id=R.name,epoch=row.epoch,order=REG[t]['order'],file=key,hashes={**core,key:sha(path)},theta_sha=row.theta_sha)
        save(V/'registry.json',sel)
        pred=api_v3.load_model(t,'V3',row.model_id,V/'registry.json')
        X=T.tensor(x,requires_grad=True);F=T.tensor(f)
        ix=[0,49,1201,5789,9499]
        ref=evaluate(t,X[ix],F,p);actual=pred(X[ix],F)
        for j,i in enumerate(ix):
            single=pred(X[i],F)
            for key in actual:
                T.testing.assert_close(actual[key][j],single[key][0],rtol=1e-9,atol=1e-12)
                T.testing.assert_close(actual[key][j],ref[key][j],rtol=1e-12,atol=1e-12)
            logs.append(dict(topology=t,uid=b.uid[i],batch_delta=(ref['H_complex'][j]-actual['H_complex'][j]).abs().max().item(),single_delta=(ref['H_complex'][j]-single['H_complex'][0]).abs().max().item()))
        ad,fd=[T.autograd.grad(w['H_real'].mean()+w['H_imag'].mean(),X)[0] for w in (actual,ref)]
        T.testing.assert_close(ad,fd)
        assert T.isfinite(ad).all() and ad.abs().max()>0
        X=X.detach()
        for version,old in [('V1',v1(t)),('V2',refs(t)[1])]:
            for j,h in enumerate(p-old):theta_diff.append(dict(topology=t,from_version=version,index=j,delta=float(h),abs_delta=abs(float(h))))
            for j,(before,after) in enumerate(zip(devices(t,X,old),devices(t,X,p))):
                ratio=(after/before).numpy()
                dev.append(dict(topology=t,from_version=version,branch='main' if j<9 else 'aux',field=['gm','gds','gs','gd','db','ground','transfer','out','tau'][j%9],median_ratio=np.median(ratio),p05=np.quantile(ratio,.05),p95=np.quantile(ratio,.95)))
        for line in reg.drop_duplicates('alias').itertuples():
            k=line.alias
            p0=T.tensor(read(R/t/'common_prior.json')['theta'],dtype=T.float64) if k.startswith('G5') else prior(t)
            gr=gradients(t,b,x,f,r,theta(R,t,line),p0,retrieve(Q,t,k),retrieve(Q,t,k,'pole_zero_metrics'),k)
            grad+=gr
        print(t,'gradients',len(grad),flush=True)
        del r
    save(V/'input_schema.json',schema)
    shutil.copytree(V,Q/'selected_models',dirs_exist_ok=True)
    table(Q/'reload.csv',logs)
    table(Q/'device_changes.csv',dev)
    table(Q/'parameter_changes.csv',theta_diff)
    z=pd.DataFrame(grad,columns='topology alias uid sample_id case output checks worst_variable auto fd step scaled_error worst_absolute_variable absolute_error over_1e4neg'.split())
    table(Q/'gradient_validation.csv',z)
    table(Q/'gradient_summary.csv',z.groupby(['topology','alias']).agg(samples=('uid','nunique'),checks=('checks','sum'),max_abs=('absolute_error','max'),max_scaled=('scaled_error','max'),fail=('over_1e4neg','sum')).reset_index())
    print(z.checks.sum(),z.absolute_error.max(),z.scaled_error.max(),z.over_1e4neg.sum())
    (Q/'model_contract.md').write_text("""# V3 正向接口

进入 selected_models 或独立模型目录。需要 Python 与 PyTorch。只接受注册表中的完整模型编号，示例使用固定的 IND 候选。

~~~python
from api_v3 import load_model
predict = load_model('CTLE-IND', 'V3', '"""+R.name+"""_CTLE-IND_G4_P2')
y = predict(circuit_parameters, frequency_hz)
~~~

参数为 [D] 或 [B,D] 的正值实数，频率为 [F] Hz。实际顺序、SI 单位、设计上下界和步长见 [input_schema](selected_models/input_schema.json)。使用者应检查分组合法性与偏置，模型不替代 OP 可行性检查。验证域为开发集参数区域和 100 kHz 到 100 GHz。输入张量可在 CPU 或 CUDA。无需 Spectre 或 OP 标签，内部使用 float64 和 complex128。

H=(Vout+−Vout−)/(net3−net4)，s=j2πf。返回 H_complex、H_real、H_imag、magnitude_db、phase_deg 主值，形状 [B,F]。numerator_coefficients 和 denominator_coefficients 按 s 升幂，后者含 (1+s·tau)，base_denominator 不含该项。tau 单位为秒。SD 分子和完整分母阶数 2 和 3，其余为 3 和 4。保留右半平面零点。Path 长记忆、低增益和抵消区域需额外校核。外部库若使用降幂应反转系数并检查频率缩放。

每个 registry.json 条目锁定模型文件与方程哈希。旧版调用继续用 MC-CPLX-01/src/api.py 的 load_model 和各自显式版本编号，V3 保持同样的参数及返回键。未更改旧注册表。
""",'utf8')
