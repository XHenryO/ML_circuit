"""Paired plots from frozen tables, plus separate, append-only A3 publication."""
from .common import *
from ..physical.plots import canvas,finish,plt,COL
from .spectre_export import folder
import markdown

def plots(r,out,df,checks,pred,f,actual=None):
    live=actual is not None
    title='Spectre AC' if live else 'Model C V2'
    tag=title+'   /   CTLE-IND   /   56 GBd   /   20 GHz Butterworth   /   8 SPS   /   three test seeds'
    items=read(r/'candidates/plan.json')
    labs=[a['base_sample'] for a in items[::4]]
    ord0=[a['anchor_uid'] for a in items[::4]]
    (out/'figures').mkdir()
    gallery=[]
    def done(name,caption):
        finish(fig,out,name)
        gallery.append('!['+caption+'](figures/'+name+'.png)\n\n*'+caption+'*')
    if not live:
        fig,axes=canvas('01   Initial CTLE responses','V2   /   six independent anchors   /   100 kHz to 100 GHz   /   raw differential polarity',1,2,12,5)
        for k,a in enumerate(items[::4]):
            h=pred[a['candidate_uid']]
            axes[0].semilogx(f/1e9,20*np.log10(abs(h)),label=labs[k])
            axes[1].semilogx(f/1e9,np.unwrap(np.angle(h))*180/np.pi)
        axes[0].legend(fontsize=8)
        for ax,unit in zip(axes,['Magnitude (dB)','Phase (deg)']):ax.set(xlabel='Frequency (GHz)',ylabel=unit)
        done('base','六个起点的复频响，保留原始极性。')
        fig,axes=canvas('02   Parameter sensitivity',tag.split('three test seeds')[0]+'F gradient stream 40402',1,1,12,5)
        z=csv(r/'gradients/gradient_values.csv').pivot(index='anchor_uid',columns='parameter',values='grad_z').loc[ord0,ORDER].values
        w=z/np.linalg.norm(z,axis=1,keepdims=True)
        ax=axes[0]
        im=ax.imshow(w,cmap='RdBu_r',vmin=-1,vmax=1,aspect='auto')
        ax.set(xticks=range(7),yticks=range(6),xticklabels=ORDER,yticklabels=labs)
        ax.grid(False)
        for j,k in np.ndindex(w.shape):ax.text(k,j,f'{w[j,k]:+.3f}',ha='center',va='center',color='white' if abs(w[j,k])>.6 else '#152d43')
        fig.colorbar(im,ax=ax,label='Signed component / L2 norm')
        done('gradient','归一化对数参数空间的带符号单位梯度。')
    for is_phase in [False,True]:
        unit='Phase (deg)' if is_phase else 'Magnitude (dB)'
        fig,axes=canvas('CTLE frequency response   /   '+unit,title+'   /   solid = '+title+('   /   dashed = V2' if live else '')+'   /   1201 points from 100 kHz to 100 GHz',2,3,14,8)
        for k,ax in enumerate(axes):
            for j,a in enumerate(items[4*k:4*k+4]):
                for signal,ls in ([(actual.get(a['simulation_uid']),'-'),(pred[a['candidate_uid']],'--')] if live else [(pred[a['candidate_uid']],'-')]):
                    if signal is None:continue
                    y=np.unwrap(np.angle(signal))*180/np.pi if is_phase else 20*np.log10(abs(signal))
                    ax.semilogx(f/1e9,y,ls,color=COL[j],label=a['version'] if ls=='-' else None,lw=1.3)
            ax.set(title=labs[k],xlabel='GHz',ylabel=unit)
        if axes[0].lines:axes[0].legend(fontsize=7,ncol=2)
        done('phase' if is_phase else 'magnitude','四种参数的'+('相位' if is_phase else '幅度')+'响应。')
    fig,axes=canvas('Paired decision MSE',tag,2,3,14,8)
    for k,ax in enumerate(axes):
        for j,mode in enumerate(['F','R']):
            g=checks[(checks.anchor_uid==ord0[k])&(checks['mode']==mode)].iloc[0]
            ax.bar(np.arange(4)+.33*j,g[VERS].astype(float),.33,label=mode,color=COL[j])
        ax.set(title=labs[k],ylabel='Decision MSE',xticks=np.arange(4)+.165,xticklabels=VERS)
        ax.legend(fontsize=8)
    done('mse','F 固定接收与 R 重校准，按起点分别显示。')
    fig,axes=canvas('Local changes relative to BASE',tag,1,3,14,5.4)
    for ax,version in zip(axes,VERS[1:]):
        q=df[df.version==version]
        z=q[q['mode']=='F'].set_index('anchor_uid').loc[ord0]
        series=[('F linear',z.first_order_F),('V2 F',z.delta_model)] if live else [('F linear',z.first_order_F)]
        series.extend((title+' '+m,q[q['mode']==m].set_index('anchor_uid').loc[ord0].delta) for m in ['F','R'])
        for j,(name,y) in enumerate(series):
            ax.bar(np.arange(6)+j*.19,y,.18,label=name,color=COL[j])
        ax.axhline(0,color='k',lw=.6)
        ax.set(title=version,ylabel='Delta MSE',xticks=np.arange(6)+.25,xticklabels=range(1,7),xlabel='Anchor #')
        ax.legend(fontsize=7)
    done('changes','各方向相对同一 BASE 的判决损失变化，负值为降低。')
    fig,axes=canvas('Local errors and influence',tag,1,2,12,5)
    for mode,ax in zip(['F','R'],axes):
        for v in VERS[1:]:
            z=df[(df['mode']==mode)&(df.version==v)]
            ax.errorbar(range(1,7),z.error,yerr=z.seed_std,marker='o',lw=1,capsize=3,label=v)
        ax.axhline(0,color='k',lw=.5)
        ax.set(title=mode,xticks=range(1,7),xlabel='Anchor #',ylabel='AC - V2 delta MSE' if live else 'V2 - F linear delta MSE')
        ax.legend()
    done('outliers','变化预测残差和跨种子标准差。R 与 F 一阶差另含重校准效应。')
    trace=out/'spectre_eye_samples.csv' if live else r/'predictions/eye_samples.csv'
    if trace.stat().st_size>5:
        eyes=csv(trace)
        fig,axes=canvas('Raw PAM4 eyes   /   original differential polarity',title+'   /   seed 40411   /   first 128 UI   /   normalized excitation, no affine calibration   /   shared vertical scale per row',2,3,13,7.6)
        for k,j in enumerate([0,2]):
            y=[]
            for ix,a in enumerate(items[4*j:4*j+3]):
                ax=axes[k*3+ix]
                raw=eyes.loc[eyes.candidate_uid==a['candidate_uid'],'raw'].values
                if len(raw):
                    y.extend(raw)
                    ax.plot(np.arange(16)/8,raw.reshape(-1,16).T,color=COL[ix],alpha=.24,lw=.9)
                ax.set(title=labs[j]+'   '+a['version'],xlabel='UI',ylabel='Raw normalized amplitude')
            if y:
                for ax in axes[k*3:k*3+3]:ax.set_ylim(min(y)-.03,max(y)+.03)
        done('eyes','归一化激励下的未校正波形，同行统一纵轴。不能换算为真实电压。')
    if live:
        fig,axes=canvas('Transfer and hardware trade-off',tag,1,2,12,5)
        q=csv(out/'feasibility.csv')
        for mode,g in q.groupby('mode'):
            axes[0].scatter(g.delta_model,g.delta,label=mode)
            axes[1].scatter(g.power_relative*100,g.delta,label=mode)
        lo,hi=axes[0].get_xlim()
        axes[0].plot([lo,hi],[lo,hi],'k--')
        for ax,label0 in zip(axes,['V2 delta MSE','VDD power change (%)']):
            ax.set(xlabel=label0,ylabel='AC delta MSE')
            ax.legend()
        done('transfer','模型对独立 AC 的变化预测，以及功耗变化与通信变化。')
    return '\n\n'.join(gallery)

def text_report(r,out,df,checks,gallery,live):
    def s(x):return f'{x:.6g}' if np.isfinite(x) else '缺失'
    notes=['# E1-B-04A　CTLE-IND 单步通信损失梯度验证',r.name+'　·　20 GHz 低通　·　56 GBd PAM4　·　8 SPS　·　每 UI 一次判决']
    if r.name.startswith('TEST_ONLY'):notes.append('**TEST_ONLY 测试夹具，严禁作为实验数据。**')
    if live:
        base=csv(out/'base_consistency.csv')
        hw=csv(out/'power_op_summary.csv')
        notes.append(f"返回独立 Spectre AC 小信号参考。技术成功 {hw.technical_success.sum()}/24，Numeric OP 通过 {hw.op_ok.sum()}/24。通过新旧 BASE 一致性检查 {base.environment_ok.sum()}/6。")
        if not base.environment_ok.all():
            notes.append('**暂停对异常组作梯度归因。** 请核对 PDK、温度、映射、网表、激励、负载和 AC 提取。下表保留原始测量差，成功计数排除受影响组。')
        q=csv(out/'feasibility.csv')
        notes.append(f"固定接收下改善但 OP 不可行 {len(q.query('mode==\"F\" and improved_but_infeasible'))} 项。功耗明显增加且改善的条目见 feasibility.csv。MOS region_raw 沿用旧数值，region_change 表示编码变化。未校对本地 ADE 前不推断编码语义。")
    else:
        notes.append('**阶段 A1 完成。仅为冻结 V2 的离线预测。24 组含六个 BASE 均待用户本地重新仿真。尚无新 AC、OP、功耗或硬件结果。**')
    flags=csv(out/'outlier_analysis.csv')
    extreme=flags[flags.flag.eq(True)]
    notes.append('## 异常及分组')
    notes.append('先在每一模式和方向的六个起点上检查残差分布、IQR、MAD、单点平方贡献和留一影响。残差为'+('AC 变化减 V2 变化。' if live else 'V2 变化减梯度段 F 一阶预测。')+
        '标记项为 '+('、'.join(a.candidate_uid+'('+a.mode+'，平方贡献 '+format(a.squared_share,'.1%')+'，留一 MAE '+s(a.loo_mae)+')' for a in extreme.itertuples()) or '无')+
        '。按模式去除异常起点并集的结果另列在 summary_regular_difficult_full.csv，原表保留全部起点和失败。')
    if not live:
        q=csv(r/'selection/initial_candidates.csv')
        h=csv(r/'candidates/perturbation_details.csv')
        grad=csv(r/'gradients/gradient_validation.csv')
        diag=grad[grad.step==C['fd_main']]
        notes.append('## 起点与数值检查')
        notes.append('|起点|分组|历史难度|历史校准分位|最小边界余量|原功耗 mW|梯度范数|\n|---|---|---|---|---|---|---|\n'+'\n'.join(
            f'|{a.sample_id}|{a.initial_category}|{a.difficulty}|{a.calibration_percentile:.2%}|{a.margin:.5f}|{1000*a.power_w:.4g}|{a.norm_g:.5g}|' for a in q.itertuples()))
        notes.append(f"主步长 1e−5 的 {len(diag)} 项最大尺度差 {diag.scaled.max():.3g}，三档合计 {grad.passed.sum()}/{len(grad)} 通过。可微前向最大相对差 {q.forward_error.max():.3g}。18 个实际步长范围 {h.realized_step.min():.6f}–{h.realized_step.max():.6f}，最大单参数相对变化 {abs(h.relative).max():.3%}。没有触边或候补替换。方向余弦最低为 {h.direction_cosine.min():.4f}，对应 {h.loc[h.direction_cosine.idxmin(),'candidate_uid']}。W/L 格点误差分别不超过 {abs(h[h.parameter=='w_finger_m'].quantization_error).max()*1e9:.3f} 和 {abs(h[h.parameter=='l_m'].quantization_error).max()*1e9:.3f} nm。严格对称组为 001 和 003。")
    notes.append('## 配对结果')
    lines=['|模式|起点|BASE|NEG|POS|RAND|NEG变化|','|---|---|---|---|---|---|---|']
    for a in checks.itertuples():
        lines.append('|'+ '|'.join([a.mode,a.anchor_uid.split('|')[-1],*map(s,[a.BASE,a.NEG,a.POS,a.RAND,a.NEG-a.BASE])])+'|')
    notes.append('\n'.join(lines))
    for m,g in checks.groupby('mode'):
        notes.append(f"{m} 以全部 6 个起点为分母，NEG 改善 {g.neg_better.sum()}/6，POS 恶化 {g.pos_worse.sum()}/6，RAND 改善 {g.rand_better.sum()}/6。NEG 优于 RAND {g.neg_beats_rand.sum()}/6，优于 POS {g.neg_beats_pos.sum()}/6。完整 NEG < BASE < POS 有 {g.ordered.sum()}/6 组。")
    if not live:
        neg=df.query("mode=='F' and version=='NEG'")
        notes.append(f"F 下单起点相对 MSE 降幅的等权均值为 {(-neg.delta/neg.base).mean():.2%}。六起点均值由 {neg.base.mean():.6f} 到 {neg.candidate.mean():.6f}，按总体均值计算下降 {1-neg.candidate.mean()/neg.base.mean():.2%}。两种分母不同。")
        notes.append('IND_4B_001841 的 POS 在 F 下恶化，R 校准从 1.250 移到 1.125 UI 后转为改善。该差异表明接收相位能够改变对方向的判断。需要用重新仿真的 BASE 与 POS 在两种接收条件下复查。')
    else:
        for mode,w in df.groupby('mode'):
            valid=w[w.usable]
            notes.append(f"{mode} 的 18 项扰动中有效 {len(valid)}，模型方向一致 {valid.model_comparison.eq('agree').sum()}，错误接受 {valid.model_comparison.eq('false_accept').sum()}，错误拒绝 {valid.model_comparison.eq('false_reject').sum()}，含持平 {valid.model_comparison.eq('tie').sum()}，变化 MAE {s(valid.error.abs().mean())}。")
        rec=csv(out/'receiver_comparison.csv')
        notes.append('F/R 符号反转请结合门限复查。涉及 '+('、'.join(rec[rec.reversal].candidate_uid) or '无')+'。')
        notes.append('功耗增幅超过 5% 且 F 观测改善的电路为 '+('、'.join(q[(q['mode']=='F')&q.power_warning&q.status.eq('improved')].candidate_uid) or '无')+'。')
    slopes=csv(out/'central_derivatives.csv')
    notes.append('## 同序列局部方向导数')
    notes.append('沿量化后实际 POS 的单位方向。只列 F 中双侧严格对称且可用的起点。前三个数值共享 40402 梯度序列，最后一列用三条独立测试序列。'+('观测列采用 P3 的独立 AC 参考。' if live else 'A1 中观测列仍是 V2，没有引入新 AC。'))
    notes.append('|起点|V2 自动微分|V2 中心差分|观测中心差分|测试段中心差分|\n|---|---|---|---|---|\n'+'\n'.join(
        '|'+a.anchor_uid.split('|')[-1]+'|'+'|'.join(map(s,[a.ad_dot_unit_F,a.model_gradient_stream,a.observed_gradient_stream,a.observed_central]))+'|' for a in slopes[slopes.strict].itertuples()))
    notes.append('## 误差分布与异常敏感性')
    sums=csv(out/'summary_regular_difficult_full.csv')
    notes.append('|模式|分析范围|独立起点|配对数|可用|绝对误差均值|中位|最大|\n|---|---|---|---|---|---|---|---|\n'+'\n'.join(
        f'|{a.mode}|{a.scope}|{a.anchors}|{a.paired_rows}|{a.usable}|{s(a.mae)}|{s(a.median)}|{s(a.maximum)}|' for a in sums.query("group=='Full' and version=='all'").itertuples()))
    notes.append('## 解释与复核')
    notes.append('全程使用 V2 A4 seed42 epoch3。六个独立起点，各含四个配对观测。梯度只用 40402 的 16384 UI，固定 40401 的接收校准。三条测试流先按种子配对再平均。改变量超过 max(1e−6，基准 MSE 的 0.1%) 才判方向。原始极性保留，R 自身独立重校准。主结论只依据 F。')
    notes.append('在归一化 log 坐标沿单位向量走 0.01。仅 W/L 取 10/1 nm 格点。查看 perturbation_details.csv 中的实际步长、方向余弦及一阶点积。只有实际 Δz 正负对称且条件有效才做严格中心导数，详见 central_derivatives.csv。判决梯度只覆盖连续松弛模型。')
    notes.append('逐种子变化见 per_seed_changes.csv。跨种子波动只提供稳定性线索。六个起点不支持总体显著性结论。无噪声下零观测误码不等于硬件 BER 为零，AC 重建不涵盖瞬态非线性、抖动或实物表现。')
    notes.append(gallery)
    name='final_report' if live else 'report'
    body='\n\n'.join(notes)+'\n'
    (out/(name+'.md')).write_text(body,'utf8')
    html=markdown.markdown(body,extensions=['tables'])
    (out/(name+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E1-B-04A</title><style>body{max-width:1000px;margin:4% auto;color:#17364b;font:16px/1.85 Microsoft YaHei,sans-serif;padding:0 4%}strong,h2{color:#006d77}img{max-width:100%}td,th{padding:5px 12px;border-bottom:1px solid #dae3eb}th{background:#163c53;color:white}table{border-collapse:collapse}p{overflow-wrap:anywhere}</style>'+html+'</html>','utf8')

def package(dest):
    save([dict(path=p.relative_to(dest).as_posix(),sha256=sha(p),size=p.stat().st_size) for p in sorted(dest.rglob('*')) if p.is_file()],dest/'FILES.csv')
    seal(dest)
    verify(dest)

def final(r,out,df,checks,actual,pred,f):
    gallery=plots(r,out,df,checks,pred,f,actual)
    text_report(r,out,df,checks,gallery,True)
    data=r/'spectre_import/data'
    for src,dst in [('parameters.csv','spectre_parameters.csv'),('ac_response.npz','spectre_ac_response.npz'),('circuit_op.csv','spectre_op_data.csv'),
                    ('mos_op.csv','spectre_mos_op.csv'),('validation.csv','spectre_validation.csv'),('summary.json','spectre_summary.json'),('frequency.npy','frequency.npy')]:
        shutil.copyfile(data/src,out/dst)
    shutil.copyfile(r/'spectre_import/spectre_status.csv',out/'spectre_status.csv')
    shutil.copyfile(r/'spectre_import/return_signatures.json',out/'return_signatures.json')
    if r.name.startswith('TEST_ONLY'):return
    v=ROOT/'review/e1b04a'/r.name
    check(v/'checksums.sha256',read(r/'release/result.json')['sha256'])
    verify(v)
    target=v/'A3'
    must(not target.exists(),'A3 exists')
    draft=r/('A3_'+uuid.uuid4().hex[:5])
    shutil.copytree(out,draft)
    shutil.copyfile(r/'logs/commands.log',draft/'commands.log')
    package(draft)
    draft.rename(target)
    print('Published A3',target)

def release(r):
    from .evaluate import analyze
    dest=ROOT/'review/e1b04a'/r.name
    must(not dest.exists(),'published')
    dest.parent.mkdir(exist_ok=True,parents=True)
    d=r/'release/draft'
    d.mkdir()
    for sub in ('manifest','selection','gradients','candidates','predictions','validation'):
        for p in (r/sub).iterdir():
            if p.is_file() and p.name not in ('checksums.sha256','plan.json') and p.suffix not in ('.npz','.npy'):
                shutil.copyfile(p,d/p.name)
    for p in [DOC/'README.md',DOC/'spectre_instructions.md',DOC/'UPLOAD_GUIDE.md',SRC/'recompute.py',r/'spectre_export/deck_audit.csv',r/'logs/commands.log']:
        shutil.copyfile(p,d/p.name)
    write(d/'stages.json',[read(p) for p in sorted((r/'logs').glob('*.json'))])
    write(d/'deployment_sha256.json',{p.name:sha(p) for p in folder(r).iterdir()})
    write(d/'review_code.json',{p.name:sha(p) for p in sorted(SRC.glob('*')) if p.is_file()})
    df,checks=analyze(r,d)
    with np.load(r/'predictions/prediction_frequency.npz',allow_pickle=False) as z:
        pred=dict(zip(z['sample_ids'],z['H_real']+1j*z['H_imag']))
        gallery=plots(r,d,df,checks,pred,z['frequency'])
    text_report(r,d,df,checks,gallery,False)
    package(d)
    subprocess.run([sys.executable,'-B',str(d/'recompute.py')],check=True)
    d.rename(dest)
    write(r/'release/result.json',dict(folder=dest.relative_to(ROOT).as_posix(),sha256=sha(dest/'checksums.sha256')))
    print(dest)

