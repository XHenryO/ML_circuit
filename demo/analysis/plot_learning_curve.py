"""Publication-style static charts from Step 3C independently computed tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'demo/reports/step3c_learning_curve_analysis'
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
TOP=['SD-CTLE','CTLE-IND','CTLE-RC','CTLE-Path']
COL=dict(zip(TOP,['#2674b8','#db8625','#2c9869','#9950a2']))
SIZES=[500,1000,2000,3000,4000]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'figure.dpi':110,'savefig.dpi':220,'legend.fontsize':8})
def read(n):return pd.read_csv(OUT/(n+'.csv'))
def line(ax,d,metric,label,color=None,percent=False):
    a=d.groupby('size')[metric].agg(['mean','std','count']); x=a.index.to_numpy()
    ax.plot(x,a['mean'],marker='o',ms=4,label=label,color=color)
    if (a['count']>1).any():ax.fill_between(x,a['mean']-a['std'],a['mean']+a['std'],alpha=.12,color=color)
    ax.set_xticks(SIZES);ax.set_xlabel('Training samples per topology (total = 4 x)')
    if percent:ax.yaxis.set_major_formatter(PercentFormatter(1))
def finish(fig,name,title,gnn=False):
    note='GNN: descriptive mean +/- SD across 3 recorded CPU runs; software differs by seed.' if gnn else 'Mean +/- sample SD across 3 training seeds; fixed validation n=2,000; subset seed=42.'
    fig.suptitle(title,fontsize=14,y=1.02);fig.text(.5,-.015,note,ha='center',fontsize=8)
    fig.tight_layout();fig.savefig(FIG/(name+'.png'),bbox_inches='tight');fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def panel_curves(data,specs,name,title,topologies=False,gnn=False):
    fig,axs=plt.subplots(int(np.ceil(len(specs)/2)),2,figsize=(12,3.5*int(np.ceil(len(specs)/2))),squeeze=False)
    for ax,(m,label,pct) in zip(axs.flat,specs):
        if topologies:
            for t in TOP:line(ax,data[data.topology==t],m,t,COL[t],pct)
        else:line(ax,data,m,label,'#2674b8',pct)
        ax.set_ylabel(label);ax.set_title(label);ax.legend()
    for ax in list(axs.flat)[len(specs):]:ax.remove()
    finish(fig,name,title,gnn)

def main():
    m=read('mlp_learning_curve_runs');mt=read('mlp_topology_curve_runs');g=read('gnn_learning_curve_runs');gt=read('gnn_topology_curve_runs');b=read('gnn_band_curve_runs');c=read('gnn_circuit_curve_runs');group=read('sampling_group_analysis_runs');hist=read('training_convergence');inv=read('experimental_inventory');inv=inv[inv.selected]
    fig,axs=plt.subplots(2,3,figsize=(16,8))
    for metric,label in [('accuracy','Top-1'),('top2','Top-2'),('top3','Top-3')]:line(axs[0,0],m,metric,label,percent=True)
    for metric,label in [('train_accuracy_best_online','Training (online, best epoch)'),('accuracy','Validation (best checkpoint)')]:line(axs[0,1],m,metric,label,percent=True)
    line(axs[0,2],m,'macro_f1','Macro F1',percent=True)
    for metric,label in [('train_loss_best_online','Training (online, best epoch)'),('val_loss','Validation (best checkpoint)')]:line(axs[1,0],m,metric,label)
    for seed in [42,43,44]:line(axs[1,1],m[m.seed==seed],'accuracy',f'Seed {seed}',percent=True)
    mg=read('marginal_gain_runs');part=mg[(mg.model=='mlp')&(mg.topology=='ALL')&(mg.metric=='accuracy')]
    a=part.groupby('to_size').gain_pp.agg(['mean','std']);axs[1,2].errorbar(a.index,a['mean'],yerr=a['std'],fmt='o-',capsize=4);axs[1,2].axhline(0,color='gray',lw=.8);axs[1,2].set_xlabel('Interval ending size / topology');axs[1,2].set_ylabel('Paired accuracy gain (percentage points)')
    for ax,title in zip(axs.flat,['Validation ranking accuracy','Train / validation accuracy','Macro F1','Cross-entropy (batch-mean)','Training seed stability','Adjacent interval gain']):ax.set_title(title);ax.legend() if ax.get_legend_handles_labels()[0] else None
    finish(fig,'mlp_overview','MLP learning curves')
    panel_curves(mt,[('recall','Recall',True),('f1','F1 score',True),('top2','Top-2 accuracy',True),('errors','Misclassified validation samples',False)],'mlp_topologies','MLP per-topology performance',True)
    cm=read('mlp_confusion_analysis_runs');fig,axs=plt.subplots(1,5,figsize=(19,4))
    for ax,n in zip(axs,SIZES):
        a=cm[cm['size']==n].groupby(['true','predicted'])['count'].mean().unstack().reindex(index=TOP,columns=TOP).to_numpy()
        ax.imshow(a,vmin=0,vmax=500,cmap='Blues');ax.grid(False);ax.set_title(f'{n:,} / topology');ax.set_xticks(range(4),['SD','IND','RC','Path'],rotation=30);ax.set_yticks(range(4),['SD','IND','RC','Path']);ax.set_xlabel('Predicted');ax.set_ylabel('True')
        for i in range(4):
            for j in range(4):ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',color='white' if a[i,j]>270 else 'black',fontsize=8)
    finish(fig,'mlp_confusion_matrices','Mean confusion counts (500 validation samples / topology)')
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    line(axs[0],m,'sd_to_rc_rate','SD -> RC',COL['SD-CTLE'],True);line(axs[0],m,'rc_to_sd_rate','RC -> SD',COL['CTLE-RC'],True);axs[0].set_ylabel('Fraction of source topology')
    for t in TOP:line(axs[1],mt[mt.topology==t],'errors',t,COL[t])
    line(axs[2],m,'confusion_error_share','SD / RC fraction of all errors',percent=True)
    for ax in axs:ax.legend()
    finish(fig,'mlp_confusion_composition','Classification error composition')
    panel_curves(g,[('rmse_db','Magnitude RMSE (dB)',False),('mae_db','Magnitude MAE (dB)',False),('p50_db','Sample RMSE P50 (dB)',False),('p95_db','Sample RMSE P95 (dB)',False),('mean_frequency_r2','Mean frequency R-squared',False),('frac_le_1','Fraction with sample RMSE <= 1 dB',True)],'gnn_overview','GNN overall physical-unit performance',gnn=True)
    panel_curves(gt,[('rmse_db','Full-band RMSE (dB)',False),('mae_db','Full-band MAE (dB)',False),('p95_db','Sample RMSE P95 (dB)',False),('frac_le_1','Fraction with RMSE <= 1 dB',True),('sse_share','Fraction of total squared error',True),('rmse_core_db','10-40 GHz RMSE (dB)',False)],'gnn_topologies','GNN per-topology learning curves',True,True)
    for t in TOP:
        panel_curves(gt[gt.topology==t],[('rmse_db','Full-band RMSE (dB)',False),('rmse_core_db','10-40 GHz RMSE (dB)',False),('p95_db','Sample RMSE P95 (dB)',False),('mae_db','Full-band MAE (dB)',False)],'gnn_'+t,t+' detail',gnn=True)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,band in zip(axs,['5-60','10-40']):
        for t in TOP:line(ax,b[(b.topology==t)&(b.band==band)],'rmse_db',t,COL[t])
        ax.set_title(band+' GHz');ax.set_ylabel('RMSE (dB)');ax.legend()
    finish(fig,'gnn_core_bands','GNN operating-band error',True)
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    pb=b[b.topology=='CTLE-Path']
    for band in ['all','5-60','10-40','20-35','35-60']:line(axs[0,0],pb[pb.band==band],'rmse_db',band+' GHz')
    for band in ['0.0001-0.1','0.1-1','1-5','5-10','60-100']:line(axs[0,1],pb[pb.band==band],'rmse_db',band+' GHz')
    fr=read('frequency_curve');fr=fr[fr.topology=='CTLE-Path']
    for n in [500,2000,4000]:
        a=fr[fr['size']==n].groupby('frequency_hz').rmse_db.agg(['mean','std']);axs[1,0].semilogx(a.index/1e9,a['mean'],label=f'{n:,}');axs[1,0].fill_between(a.index/1e9,a['mean']-a['std'],a['mean']+a['std'],alpha=.1)
    axs[1,0].set_xlabel('Frequency (GHz)');axs[1,0].set_ylabel('RMSE (dB)');axs[1,0].axvspan(10,40,color='green',alpha=.08)
    for band in ['0.0001-0.1','0.1-1','1-5','5-10','10-20','20-40','40-60','60-100']:line(axs[1,1],pb[pb.band==band],'sse_share_of_topology',band+' GHz',percent=True)
    for ax,title in zip(axs.flat,['Operating bands','Low / high frequency diagnostics','Error spectrum','Disjoint-band squared-error shares']):ax.set_title(title);ax.legend();
    axs[0,0].set_ylabel('RMSE (dB)');axs[0,1].set_ylabel('RMSE (dB)')
    finish(fig,'path_frequency','CTLE-Path: error localization',True)
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    for metric in ['p50_db','p90_db','p95_db','p99_db']:line(axs[0],g,metric,metric.replace('_db',''))
    for metric in ['frac_le_0.5','frac_le_1','frac_le_2']:line(axs[1],g,metric,metric.replace('frac_le_','<= ')+' dB',percent=True)
    for seed in [42,43,44]:line(axs[2],g[g.seed==seed],'rmse_db',f'Seed {seed}')
    for ax in axs:ax.legend()
    axs[0].set_ylabel('Sample RMSE (dB)');axs[1].set_ylabel('Fraction of samples');axs[2].set_ylabel('Full-band RMSE (dB)')
    finish(fig,'gnn_tail_and_seed','GNN tails, tolerances and recorded seed variation',True)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for n in SIZES:
        for ax,t in zip(axs,['ALL','CTLE-Path']):
            run=inv[(inv.model=='gnn')&(inv['size']==n)&(inv.seed==42)].iloc[0];p=pd.read_csv(ROOT/run.parent/run.run/'validation/predictions.csv');p=p if t=='ALL' else p[p.topology==t];x=np.sort(p.rmse_db);ax.plot(x,np.arange(1,len(x)+1)/len(x),label=f'{n:,}')
            ax.set_xscale('log');ax.set_xlabel('Sample RMSE (dB), log scale');ax.set_ylabel('Empirical cumulative fraction');ax.set_title(t+' (seed 42 only)');ax.legend()
    finish(fig,'gnn_error_distributions','Saved sample error distributions; seed 42 only',True)
    fig,axs=plt.subplots(2,3,figsize=(16,8))
    for ax,metric in zip(axs.flat,['lf_gain_db_error','peak_gain_db_error','peaking_db_error','peak_frequency_ghz_error','interior_peak_frequency_ghz_error','bandwidth_3db_ghz_error']):
        for t in TOP:line(ax,c[(c.topology==t)&(c.grid=='direct_200')&(c.metric==metric)],'mae',t,COL[t])
        ax.set_title(metric.replace('_error','').replace('_',' '));ax.set_ylabel('MAE ('+('GHz' if 'ghz' in metric else 'dB')+')');ax.legend()
    finish(fig,'gnn_circuit_metrics','Circuit metrics estimated on the original 200-point grid',True)
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for row,kind in enumerate(['mlp','gnn']):
        h=hist[hist.model==kind]
        line(axs[row,0],h,'epochs','Completed epochs');line(axs[row,0],h,'best_epoch','Best epoch');line(axs[row,1],h,'updates','Adam updates')
        axs[row,0].set_title(kind.upper()+' epochs');axs[row,1].set_title(kind.upper()+' optimizer updates');axs[row,0].legend();axs[row,1].legend()
    finish(fig,'training_budget','Training budget is not constant as data size grows',True)
    for kind in ['mlp','gnn']:
        fig,axs=plt.subplots(1,5,figsize=(20,4))
        for ax,n in zip(axs,SIZES):
            for seed in [42,43,44]:
                r=inv[(inv.model==kind)&(inv['size']==n)&(inv.seed==seed)].iloc[0];h=pd.read_csv(ROOT/r.parent/r.run/'training_history.csv');ax.plot(h.epoch,h.val_loss,label=f'Val {seed}');ax.plot(h.epoch,h.train_loss,ls='--',alpha=.5,label=f'Train {seed}')
            ax.set_title(f'{n:,} / topology');ax.set_xlabel('Epoch');ax.set_ylabel('Cross-entropy' if kind=='mlp' else 'Standardized MSE');ax.set_yscale('log')
        axs[-1].legend(fontsize=7);finish(fig,kind+'_epoch_histories',kind.upper()+' convergence diagnostics (not the data-size curve)',kind=='gnn')
    fig,axs=plt.subplots(2,2,figsize=(14,10))
    for ax,t in zip(axs.flat,TOP):
        part=group[(group.model=='gnn')&(group.topology==t)]
        for name,d in part.groupby('sampling_group'):line(ax,d,'rmse_db',name)
        ax.set_title(t);ax.set_ylabel('Group full-band RMSE (dB)');ax.legend(fontsize=7)
    finish(fig,'sampling_group_curves','Actual sampling groups: validation RMSE',True)
    fig,axs=plt.subplots(2,2,figsize=(14,10))
    for ax,t in zip(axs.flat,TOP):
        part=group[(group.model=='gnn')&(group.topology==t)&(group['size']==4000)]
        for j,(name,d) in enumerate(part.groupby('sampling_group')):
            ax.scatter(d.train_n.mean(),d.rmse_db.mean(),s=40+d.val_n.mean(),color=COL[t],alpha=.65)
            ax.annotate(name.replace('high_frequency','HF'),(d.train_n.mean(),d.rmse_db.mean()),xytext=(4,5 if j%2 else -12),textcoords='offset points',fontsize=7)
        ax.set_title(t);ax.set_xlabel('Actual training samples in group');ax.set_ylabel('Validation RMSE (dB)');ax.margins(.18)
    finish(fig,'sampling_coverage_error','Group coverage vs residual error at 4,000 / topology',True)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,metric in zip(axs,['rmse_db','rmse_core_db']):
        for t in ['ALL']+TOP:
            q=mg[(mg.model=='gnn')&(mg.topology==t)&(mg.metric==metric)];a=q.groupby('to_size').gain_per_1000.agg(['mean','std']);ax.errorbar(a.index,a['mean'],yerr=a['std'],fmt='o-',capsize=3,label=t,color=COL.get(t,'black'))
        ax.axhline(0,color='gray',lw=.8);ax.set_xlabel('Interval ending size / topology');ax.set_ylabel('RMSE reduction per +1,000 / topology (dB)');ax.set_title(metric);ax.legend()
    finish(fig,'gnn_marginal_gain','Paired marginal improvements, normalized by sample increment',True)
    # Same UID, true curve and saved seed-42 predictions; no forward pass.
    path=read('path_sample_analysis');chosen=path.head(3).uid.tolist()+path[(path.numeric_op_pass)&(~path.uid.isin(path.head(3).uid))].head(3).uid.tolist()
    fig,axs=plt.subplots(2,3,figsize=(16,8));arrays={}
    for n in [500,2000,4000]:
        r=inv[(inv.model=='gnn')&(inv['size']==n)&(inv.seed==42)].iloc[0]
        with np.load(ROOT/r.parent/r.run/'validation/responses.npz') as z:arrays[n]=(z['uid'],z['frequency_hz'],z['true_db'],z['predicted_db'])
    for ax,uid in zip(axs.flat,chosen):
        for n in [500,2000,4000]:
            u,hz,truth,pred=arrays[n];j=np.flatnonzero(u==uid)[0]
            if n==500:ax.semilogx(hz/1e9,truth[j],color='black',lw=2,label='True')
            ax.semilogx(hz/1e9,pred[j],label=f'{n:,} / topology')
        rr=path[path.uid==uid].iloc[0];ax.set_title(f'{rr.sample_id} | OP {rr.numeric_op_pass}\n{rr.sampling_group}');ax.set_xlabel('Frequency (GHz)');ax.set_ylabel('Magnitude (dB)');ax.axvspan(10,40,color='green',alpha=.08);ax.legend(fontsize=7)
    finish(fig,'path_worst_responses','Persistent CTLE-Path errors: saved seed-42 predictions',True)
    evidence=read('stage4c_group_evidence');fig,axs=plt.subplots(2,2,figsize=(14,10))
    for ax,t in zip(axs.flat,TOP):
        part=evidence[evidence.topology==t]
        for j,(_,r) in enumerate(part.iterrows()):
            ax.scatter(r.core_hit_rate*100,r.novel_rate_other_AB_mag_op*100,s=60+r.rmse_db_mean*130,c=[COL[t]],alpha=.7)
            ax.annotate(r.sampling_group.replace('high_frequency','HF'),(r.core_hit_rate*100,r.novel_rate_other_AB_mag_op*100),xytext=(3,5+j%2*8),textcoords='offset points',fontsize=7)
        ax.set_title(t);ax.set_xlabel('Historical Stage 4B core-target hit rate (%)');ax.set_ylabel('Novel vs other AB topologies, OP subset (%)');ax.margins(.25)
    finish(fig,'stage4c_evidence','Sampling evidence: target coverage, uniqueness, residual error (bubble size)',True)
    print('Figures',len(list(FIG.glob('*.png'))))

if __name__=='__main__':main()
