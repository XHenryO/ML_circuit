"""Assemble a sealed, self-contained review after validating every producer."""
from .common import *
STAGES=['A','B','stats','rank','fine','C']
def collect(root,d):
    meta=read(root/'experiment.json')
    meta['stages']={}
    for key0 in STAGES:
        src=root/key0
        verify(src)
        info=read(src/'stage.json')
        assert info['run']==root.name and info['status']=='completed'
        for f,h in info['signatures'].items():check(SRC/f,h)
        meta['stages'][key0]=info
        for p in src.glob('*.csv'):
            assert not (d/p.name).exists()
            shutil.copyfile(p,d/p.name)
    for sub in ['stats/per_seed_metrics','stats/per_design_metrics','fine/representative_cases']:
        shutil.copytree(root/sub,d/Path(sub).name)
    for p in [DOC3/k for k in ['input_audit.md','uid_audit.csv','model_registry.json','inputs.json','protocol.md']]+[
            SRC/'recompute.py',B/'benchmark_manifest.json',B/'designs.csv',root/'commands.log',root/'B/device.json']:
        shutil.copyfile(p,d/p.name)
    write(d/'resolved_config.json',dict(protocol=K,system=C))
    write(d/'experiment_manifest.json',meta)
    u=csv(d/'communication_summary.csv')
    save(u[u.topology.notna()&u.fc.isna()],d/'summary_by_topology.csv')
    save(u[u.topology.isna()&u.fc.notna()],d/'summary_by_channel.csv')
    return meta

def manifest(d):
    docs=[dict(path=p.relative_to(d).as_posix(),size=p.stat().st_size,sha256=sha(p)) for p in sorted(d.rglob('*')) if p.is_file()]
    assert max(a['size'] for a in docs)<100000000
    save(docs,d/'FILES.csv')
    seal(d)
    subprocess.run([sys.executable,'-B',str(d/'recompute.py')],check=True)

def supplemental(d,out):
    """Post-hoc checks with a different propagator. Preserve original FD flags."""
    from .v2 import pairs,coefficients
    from ..physical.base import sequence
    from ..physical.reference import grid,symbols,synth,response_grid,calibrate,capture,NAMES
    import torch
    tab=csv(d/'per_seed_metrics/g64_42.csv').set_index(['uid','fc'])
    des=csv(d/'designs.csv').set_index('uid')
    m=csv(d/'gradient_validation.csv')
    cohort=csv(d/'gradient_cohort.csv')
    rng=np.random.default_rng(K['random'])
    dx={}
    for t,g in cohort.groupby('topology'):
        order=model(t)['order']
        for uid in g.uid:
            v=rng.standard_normal((2,len(order)))
            dx[uid]=dict(zip(order+['dir0','dir1'],np.vstack([np.eye(len(order)),v/np.linalg.norm(v,axis=1)[:,None]])))
    test,cal=sequence(42,1),sequence(42,0)
    imp=np.zeros_like(test);imp[0]=1
    res=[]
    for a in m[~m.ok].itertuples():
        t,uid=a.topology,a.uid
        q=tab.loc[uid,a.fc]
        x=np.log(des.loc[uid,model(t)['order']].values.astype(float))
        def cpu(offset):
            z=np.exp(x+offset*dx[uid][a.direction])
            lo,hi=limit(t)
            assert ((lo<z)&(z<hi)).all()
            n,b,_=coefficients(t,torch.tensor(z[None]))
            ss=system(tf(n[0].numpy(),b[0].numpy()),a.fc)
            if a.objective=='isi':
                p=periodic(ss,imp,64)[a.d+np.arange(-24,25)*64]
                return np.sum((np.delete(p,24)/p[24])**2)
            v=periodic(ss,test,64)
            if a.objective=='power':return (v[5120:16464*64]**2).mean()
            g,h=q.V2_own_gain,q.V2_own_bias
            if a.objective=='affine':
                y=periodic(ss,cal,64)[5120+a.d:4176*64+a.d:64]
                g,h=np.linalg.lstsq(np.column_stack((y,np.ones(len(y)))),cal[80:4176],rcond=None)[0]
            return ((v[5120+a.d:16464*64+a.d:64]*g+h-test[80:16464])**2).mean()
        for step in sorted({a.step,1e-5,1e-4}):
            fd=(cpu(step)-cpu(-step))/(2*step)
            e=abs(fd-a.ad)
            rel=e/max(abs(a.ad),abs(fd),1e-11)
            res.append(dict(uid=uid,fc=a.fc,direction=a.direction,objective=a.objective,original_step=a.step,original_fd=a.fd,
                ad=a.ad,step=step,independent_fd=fd,absolute=e,scaled=rel,ok=e<=1e-8 or rel<=1e-4))
    save(res,out/'gradient_replay.csv')
    # 40 GHz historical cases and rank reversals, plus largest 128 SPS taper EW shift per channel.
    picks=csv(d/'ranking_metrics.csv').query("metric=='mse' and scope!='All' and version=='V2' and s==64 and fc==40 and rule=='cal' and seed==0 and pred_rank>1")
    targets={(uid,40) for uid in set(picks.proxy_uid)|set(picks.best_uid)|set(des[des.sample_id.isin(K['historical'][:3])].index)}
    sens=csv(d/'reference_sensitivity.csv').query("seed==42")
    for fc,g in sens.groupby('fc'):targets.add((g.loc[g.edge90_delta_ew.idxmax(),'uid'],fc))
    rows=[]
    for t in K['expected']:
        subset=[(uid,fc) for uid,fc in sorted(targets) if des.loc[uid,'topology']==t]
        if not subset:continue
        f,H,ids=ac_data(t)
        a,z=load(t)
        for uid,fc in subset:
            i=pd.Index(ids).get_loc(uid)
            ss=system(pairs(t,a,z,[i])[0][1],fc)
            for name in ['V2','AC']:
                def trace(split,pulse=False):
                    x,X=symbols(42,split)
                    if name=='V2':return periodic(ss,imp if pulse else x,512)
                    freq,w=grid(len(x),fc)
                    return synth(response_grid(f,H[i],freq)*w,len(x),512,None if pulse else X)
                c,y,p=trace(0),trace(1),trace(1,True)
                for s in [64,128,256,512]:
                    step=512//s
                    d0=calibrate(c[::step],cal[80:4176],s)
                    vals=capture(y[::step],p[::step],test[80:16464],s,d0)
                    if s==64:assert abs(tab.loc[uid,fc][name+'_own_mse']-vals[5])<1e-8
                    rows.append(dict(uid=uid,fc=fc,version=name,s=s,seed=42,**dict(zip(NAMES,vals))))
                del c,y,p
        del H
    save(rows,out/'dense_grid.csv')

def eyes(d):
    cols=['uid','fc','s','seed','AC_own_open','V1_own_open','V2_own_open']
    tab=csv(d/'designs.csv').query('numeric_op_pass')[['uid','topology']]
    eye=[]
    for p in sorted((d/'per_seed_metrics').glob('g64_*.csv')):
        a=csv(p,usecols=cols).merge(tab,on='uid')
        for name in ('V1','V2'):
            q=a[['fc','seed','topology']].assign(model=a[name+'_own_open'],truth=a.AC_own_open)
            eye.append(q.value_counts().reset_index().assign(version=name))
    save(pd.concat(eye),d/'eye_pass.csv')
def guide(d,rid):
    (d/'README.md').write_text(f"""# E1-B-03 · 独立复核

运行编号 {rid}。建议从 [摘要](executive_summary.md)、[报告](report.html)、[12 组判定](acceptance.csv) 或 [文件清单](FILES.csv) 进入。

在本目录运行 python -B recompute.py。需 Python 3.11+、NumPy、SciPy、pandas。无需 GPU、上游 AC 或权重。读取 SHA256 与尺寸，核对注册表、基准、UID、OP、三档差分和数值门槛，独立聚合 48,000 条记录，复算配对均值、留一和平方贡献、主要 MSE 名次、五指标全表 Top-K、入围池冠军与方向符号。PASS 表示记录和复算吻合。原数值超差仍按 ok 列保留。脚本不从原始器件重生波形，不认证硬件或外部来源可信度。对外核验时另存顶层 checksums.sha256 摘要。

## 文件与单位

- benchmark_manifest.json 原样记录 E1-B-02。resolved_config.json 的 protocol 记录新增覆盖，system 保留历史通信合同。model_registry.json 专指 V2。V1 见 v1_registry.json。inputs.json 以仓库根为起点。uid_audit.csv 的拓扑也可从完整 UID 第一段读取。
- A 查看 coefficient_validation、state_space_validation、stability_summary、pulse_tail、sps_convergence。tau 单位秒，slow_ui 为 UI，pz_gap 为每对差模长除以两者较大模长的最小值，rhp_zeros 汇总为计数。
- B 查看 per_seed_metrics/g倍率_种子.csv。uid、fc（GHz）、s（SPS）、seed 为联合键。V1/V2 为 P1，F1/F2 为 P2，AC 为 P3。fixed/shared/own 是 R1/R2/R3 测试，cal 为 R3 校准选型。time 与 ew 单位 UI。每行每路径共测试 16384 符号，bits 给出测试位数。raw 为校准前眼高，norm_eh 为 raw_eh 除以主游标绝对值。drift 为每 256 UI 分块均值的标准差。wave 是按第二路径能量归一化的误差，max 为绝对最大差，corr 为原始相关，disagree 为判决分歧比例。
- per_design_metrics 先计算各次绝对误差后再平均。seed=0 表示可用种子平均，16、32 仅有种子 42。带 own/cal 的字段是原值。communication_summary 的空拓扑或信道表示合并，pool 取 pass、fail、all。eye_confusion 含全样本，eye_pass 单列 64 SPS R3 通过集。frequency 的 band1/10/40 表示 1–60、10–40、40–100 GHz。frequency_system_correlation 含全设计，仅诊断。
- 异常分析分为 outlier_pass、outlier_fail、outlier_all。summary_regular_difficult_full 的 all 含 Fail。worst_samples 取 V2 误差前五含边界。v1_v2_comparison 报 UID bootstrap 区间。special_cases 的 reason 可多选。
- ranking_metrics 中 pred_rank 是代理首选的参考名次，ref_rank 方向相反。topk.csv 合并 recall、regret、relative，slots 为实际名额，百分比向上取整。best_candidates 为校准 MSE 前 20。recommended_candidates 是按拓扑分列的 64 SPS 三种子 V2 校准入围列表，保留实际设计参数，空单元格对应不适用的拓扑参数。topology_selection 为联合池，pairwise_ranking 为跨拓扑。cross_sps 对照固定 64 SPS P3 三种子均值。ranking_reversals 为前 10% 近并列敏感性，严格计数见主表。空相关或相对量表示无定义。
- shortlist 与 fine_designs 的 in_pool 才进入 128 排名。per_seed128、reference_sensitivity 保留全部诊断。band_ranking 的 unstable 和 stable_wrong 固定比较 base 与 edge90 两窗，discordant 固定 base，其余指标各按 band。dense_grid 和 gradient_replay 是事后补充，未替换初始结果。representative_cases 仅保留精选片段，插图用前 96 UI 的 2 UI 折叠，指标用完整测试段。
- C 查看 gradient_cohort、gradient_forward、gradient_validation、gradient_direction_validation。direction 为 log 坐标名或单位向量，随机数按 protocol.random、拓扑排序和 cohort 顺序生成。d 为 64 SPS 下的整数采样索引。direction 表的 grad/model/ac 均为固定中心接收条件下的 MSE 变化。
- experiment_manifest.json 汇集环境、签名、正式步骤时间和资源。commands.log 为正式阶段启动命令，events.jsonl 截至发布启动，最终核验记录另存项目 docs/e1b03。报告和图的相对路径请一并保留。
""",'utf8')
    (d/'UPLOAD_GUIDE.md').write_text(f"""# 后续共享范围

本次仅本地保存。若另行要求上传供外部验收，应按内容复核以下项目，并保持签名文件字节及换行不变。

1. E2E/review/e1b03/{rid}/ 全目录。包括两级指标、短名单、梯度、精选波形、图表、报告、复算脚本与清单。逐种子表是最终评价记录。完整文件列表见 FILES.csv，另带该表自身和 checksums.sha256。
2. E2E/e1b03.py、E2E/src/e2e/e1b03/*.py、E2E/tests/test_e1b03.py、E2E/configs/e1b03/formal.json 和 E2E/docs/e1b03/。运行事件快照已随复核目录保存。若目标端没有 E2E 公共代码，复现实验还需 experiment_manifest.json.pinned 所列 physical、cascade、接收和信号代码及 E2E 依赖说明。
3. 仅留本地的内容为 E2E/runs/、dependencies/ 模型副本、原始库、其他实验权重、全部 NPZ、缓存、环境、临时产物和中断分片。无需打包。不要整仓提交。
4. 从零重跑需本地取得 inputs.json 全部上游原件，含 demo/dataset 四拓扑历史 4A+4B AC 二进制、索引与 OP，demo-Fitting/models 方程，E1-B-01 固定运行，MC-CPLX-01 指定注册表、API 和完整冻结复核目录，E2E 的固定 V1 依赖、历史 E1-B-02A/B 两个复核目录及正式配置。V2 本地快照可由 audit 从冻结系数构建。GPU 路径复用已有 demo 环境的 CUDA Torch，不要求重新拟合。
""",'utf8')

def execute(out,smoke):
    if smoke:raise ValueError('review requires the full formal matrix')
    from .writer import report
    from .graphics import charts
    import markdown
    root=out.parent
    dest=ROOT/'review/e1b03'/root.name
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():raise FileExistsError(dest)
    d=out/('draft_'+uuid.uuid4().hex[:6])
    d.mkdir()
    info=collect(root,d)
    info['review_code']=read(out/'signature.json')
    info['markdown']=markdown.__version__
    shutil.copyfile(DEP/'model_registry.json',d/'v1_registry.json')
    shutil.copyfile(ROOT/'index/e1b03/events.jsonl',d/'events.jsonl')
    eyes(d)
    winners=csv(d/'best_candidates.csv').query("version=='V2' and scope!='All' and seed==0 and s==64")
    pars=list(dict.fromkeys(k for e in read(d/'model_registry.json').values() for k in e['order']))
    designs0=csv(d/'designs.csv')[['uid','sample_id','numeric_op_pass','difficulty']+pars]
    w=winners.merge(designs0,on='uid',validate='many_to_one').sort_values(['fc','scope','pool_rank'])
    assert w.numeric_op_pass.all() and w.groupby(['scope','fc']).size().min()>=20
    save(w,d/'recommended_candidates.csv')
    guide(d,root.name)
    start=time.perf_counter()
    supplemental(d,d)
    info['posthoc']=dict(elapsed=time.perf_counter()-start,peak_process_mib=psutil.Process().memory_info().peak_wset/2**20)
    write(d/'experiment_manifest.json',info)
    print('supplementary checks',info['posthoc'],flush=True)
    charts(d)
    report(d,root)
    manifest(d)
    d.rename(dest)
    write(out/'result.json',dict(folder=dest.relative_to(ROOT).as_posix(),checksum=sha(dest/'checksums.sha256')))

