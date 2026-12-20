"""Run with python -B -m boundary41.execute [run_name]."""
from boundary41.run import *

def historical(rows,q,history):
    h=pd.concat([history.get_group((r.target_uid,r.method,r.start)) for r in rows.itertuples()])
    assert np.array_equal(h.iteration,np.tile(np.arange(201),3))
    def cube(cols):
        return h[cols].to_numpy().reshape(3,201,-1).transpose(1,0,2).copy()
    log=cube(['loss_db2']+['z_'+k for k in q.top.names])
    grad=cube(['grad_'+k for k in q.top.names])
    assert np.array_equal(log[0,:,1:],array(q.z0))
    return log,grad

def replay(jobs,h):
    results=[]
    old=csv(OLD/'candidate_results.csv')
    archive=np.load(OLD/'predictions.npz')
    for i in [0,10,20,30,38,39]:
        for m in range(2):
            rows,qs=jobs[i,m]
            q=qs['B0']
            log,grad=historical(rows,q,h)
            a=q.collect()
            j=int(a['loss'].argmin())
            s=rows.iloc[j]
            orig=old[(old.target_uid==s.target_uid)&(old.method==s.method)].iloc[0]
            errs=dict(init_db=maxerr(archive['initial_db'][orig.prediction_row],a['responses'][0,j]),
                 init_loss=maxerr(log[0,:,0],a['log'][0,:,0]),grad0=maxerr(grad[0],a['grad'][0]),
                 step1=maxerr(log[1,:,1:],a['log'][1,:,1:]),history=maxerr(log,a['log']),
                 grad_all=maxerr(grad,a['grad']),best_loss=maxerr(log[:,:,0].min(0),a['log'][:,:,0].min(0)),
                 quantized_rel=maxerr(a['quantized']/np.stack(rows.quantized_si.map(vec)),1),
                 pred=maxerr(archive['quantized_db'][orig.prediction_row],a['pred'][j]))
            results.append(dict(**s[KEY].to_dict(),**errs,selected_match=bool(s.selected),
                 steps_match=np.array_equal(a['best'],rows.best_iteration),initial_si_exact=True))
            table('baseline_replay_validation',results)
            print('Replay',i,m, max(errs.values()),flush=True)
            print(errs, s.selected,a['best'],rows.best_iteration.tolist(),flush=True)
            if i==0 and m==0:
                test=Search(q.top,q.idx,array(q.target)).run(200)
                print('original repeat',maxerr(test.log,a['log']),maxerr(test.grad,a['grad']),maxerr(test.pred,a['pred']),flush=True)
                print('history repeat',maxerr(test.log,log),maxerr(test.grad,grad),flush=True)
    return results

@torch.no_grad()
def restore(rows,q,log,grad):
    # Only forward at archived coordinates. Replay moments from archived gradients.
    z=q.z0.clone()
    opt=torch.optim.Adam([z],lr=.01)
    raw=[]
    gs=z.new_tensor(grad)
    zs=z.new_tensor(log[:,:,1:])
    for step in range(201):
        z.copy_(zs[step])
        q.forward(z)
        if step<200:
            z.grad=gs[step]
            opt.step()
            raw.append(z.clone())
    raw=torch.stack(raw)
    discrepancy=maxerr(array(raw.clamp(q.lo,q.hi)),log[1:,:,1:])
    assert discrepancy<1e-12, discrepancy
    quantized=np.stack(rows.quantized_si.map(vec))
    pred=array(predict(q.top,z.new_tensor(quantized)))
    response=array(torch.stack(q.responses))
    loss_delta=maxerr(((response-array(q.target))**2)@q.top.inputs.weights,log[:,:,0])
    assert loss_delta<1e-3,loss_delta
    assert maxerr(((pred-array(q.target))**2)@q.top.inputs.weights,rows.loss_db2.values)<1e-3
    return dict(log=log,grad=grad,raw=array(raw),responses=response,
        continuous=np.stack(rows.continuous_si.map(vec)),quantized=quantized,pred=pred,
        loss=rows.loss_db2.values,best=rows.best_iteration.values,adam_error=discrepancy,
        forward_error=loss_delta)

def prefix(rows,a,log,grad,b0):
    results=[]
    for j,(_,s) in enumerate(rows.iterrows()):
        z=a['log'][:,j,1:]
        orig=log[:,j,1:]
        counter=np.clip(a['raw'][:,j],array(b0.lo)[j],array(b0.hi)[j])
        different=np.where((np.abs(z[1:]-counter)>1e-12).any(1))[0]+1
        end=int(different[0]) if len(different) else 201
        assert end>0
        change=0
        if end<201:
            projected=np.clip(a['raw'][end-1,j],array(b0.lo)[j],array(b0.hi)[j])
            change=maxerr(projected,orig[end])
        errors=dict(z_delta=maxerr(z[:end],orig[:end]),grad_delta=maxerr(a['grad'][:end,j],grad[:end,j]),
                    loss_delta=maxerr(a['log'][:end,j,0],log[:end,j,0]),projection_residual=change)
        results.append(dict(**s[KEY].to_dict(),pre_projection_states=end,
            grad0=maxerr(a['grad'][0,j],grad[0,j]),loss0=abs(a['log'][0,j,0]-log[0,j,0]),
            first_update_same_bounds_delta=maxerr(counter[0],orig[1]),**errors))
    return results

def main():
    run=ROOT/(sys.argv[1] if len(sys.argv)>1 else datetime.now(timezone.utc).strftime('run_%Y%m%dT%H%M%SZ'))
    run.mkdir(parents=True,exist_ok=True)
    print(run,flush=True)
    inp,jobs=prepare(run)
    if '--check' in sys.argv:
        replay(jobs,csv(OLD/'optimization_history.csv').groupby(['target_uid','method','start']))
        return
    lock=run/'formal_execution.json'
    stamp=dict(executor=sha(Path(__file__)),audit=sha(run/'boundary_audit.json'),config=sha(run/'experiment_config.yaml'))
    if lock.exists(): assert jread(lock)['stamp']==stamp
    else: save(lock,dict(stamp=stamp,start=time.time()))
    h=csv(OLD/'optimization_history.csv').groupby(['target_uid','method','start'])
    tick=time.time()
    check=run/'diagnostic_replay.csv'
    if not check.exists(): replay(jobs,h)
    df=csv(check if check.exists() else TAB/'baseline_replay_validation.csv')
    assert len(df)==12 and df.selected_match.all() and df.init_db.max()<1e-4 and df.init_loss.max()<1e-4
    assert df.grad0.max()<1e-4 and df.step1.max()<1e-7 and df.best_loss.max()<1e-4
    assert df.quantized_rel.max()<.002 and df.pred.max()<.005
    print('Replay passed',time.time()-tick,flush=True)
    failed=[]
    for b in ['B1','B2','B0']:
        folder=run/DIR[b]
        prefix_rows=[]
        times=[]
        for m in range(2):
            for i in range(40):
                rows,qs=jobs[i,m]
                q=qs[b]
                path=folder/'batches'/f'{i:02}_{m}.npz'
                marker=path.with_suffix('.json')
                try:
                    log,grad=historical(rows,q,h)
                    if marker.exists():
                        info=jread(marker)
                        assert sha(path)==info['hash'] and info['stamp']==stamp
                        with np.load(path) as data: a=dict(data)
                    else:
                        start=time.time()
                        a=restore(rows,q,log,grad) if b=='B0' else q.collect()
                        info=dict(seconds=time.time()-start,stamp=stamp)
                        np.savez(path,**a)
                        info['hash']=sha(path)
                    if b!='B0': prefix_rows.extend(prefix(rows,a,log,grad,qs['B0']))
                    assert np.array_equal(a['log'][0,:,1:],array(q.z0))
                    assert np.allclose(np.clip(a['raw'],array(q.lo),array(q.hi)),a['log'][1:,:,1:],rtol=0,atol=1e-12)
                    save(marker,info)
                    times.append(info['seconds'])
                    if i%5==4: print(b,m,i+1,round(sum(times),2),flush=True)
                except Exception:
                    err=traceback.format_exc()
                    print(err,flush=True)
                    failed.append(str(path))
                    path.with_suffix('.error.txt').write_text(err)
                    if 'CUDA' in err: raise
        if prefix_rows: table(b+'_prefix_check',prefix_rows)
        inp.unchanged()
        save(folder/'runtime.json',dict(batches=len(times),seconds=sum(times),frozen=True,
            operation='history reconstruction' if b=='B0' else 'optimization'))
    assert not failed,failed
    save(run/'execution_complete.json',dict(end=time.time(),frozen=True))
if __name__=='__main__': main()
