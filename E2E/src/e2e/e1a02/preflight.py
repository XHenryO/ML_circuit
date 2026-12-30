from .common import *
def run(r,d):
    m=validate_input()
    check(SHARED/'checksums.sha256',read(ROUTE/'prepare/inputs.json')['shared_sha256'])
    check(CV/'checksums.sha256',P['parent_sha']);check(HV/'checksums.sha256',P['historical_sha'])
    verify(CV)
    for row in get(CV,'source_manifest').itertuples():check(ROOT/row.path,row.sha256)
    for k in ['fd','min_cos','abs','rel','branch_ui']:assert C[k]==TH[k]
    cf=D2/T/'coefficients.json'
    check(cf,Q['model_sha'])
    assert len(read(cf)['theta'])==91 and m['model']==H['model']==read(SHARED/'model.json')
    assert (m['model']['version'],m['model']['architecture'],m['model']['epoch'],m['model']['run_id'])==('V2','C6',3,'mc_20261227T160758_297245Z_CTLE-IND_A4_s42')
    design=ROOT.parent/'demo/dataset/CTLE-IND/design.json'
    assert read(design)['parameters']==read(SHARED/'bounds.json')==SPEC and read(design)['order']==ORDER
    assert conf==read(SHARED/'controller.json') and conf['phases']==list(np.arange(8)/8)==m['phases']
    assert [conf[k] for k in ['kp','ki','integrator_limit','block','code_count','sps','delay_blocks']]==[.03125,.000012,.00045,16,64,8,1]
    assert m['noise']['Ps']==PS==3.164603754827917 and m['noise']['sigma']==sigmas('20')
    assert (N,CAP,STEADY,m['baud'],m['sps'],m['fc_hz'],m['ppm'])==(26624,8192,16384,56e9,8,20e9,0)
    assert m['test']==P['test']==[68011,68012,68013] and m['confirm']==P['confirm']==[69011,69012,69013]
    check(SHARED/'frequency.npy',P['frequency_sha'])
    freq=np.load(SHARED/'frequency.npy')
    assert np.array_equal(FREQ,freq) and digest(freq)==Q['freq_raw'] and len(freq)==1201 and min(np.diff(freq))>0
    assert np.array_equal(noise06.band('P1')[2],np.load(SHARED/'p1_noise_weights.npy'))
    for n in [5120,18432,N]:
        z=shared().channel(n)
        for key,y in zip(['p2_signal','p2_noise'],sig.spectra(n,(FREQ,np.ones_like(FREQ,dtype=complex)))[:2]):
            assert np.array_equal(y,z[key])
    idx=get(CV,'circuit_index').set_index('case')
    hv=get(HV,'initial_candidates').set_index('slot')
    rows=[];mc=[]
    for slot,u in startpoints().iterrows():
        base=idx.loc[case(slot)];x=params(u)
        assert u['case']==case(slot) and base.iteration==0 and legal(x)
        assert u.sample_id==base.sample_id==hv.loc[slot].sample_id==P['samples'][slot-3]
        assert np.array_equal(x,params(base)) and np.array_equal(x,params(hv.loc[slot]))
        assert param_hash(x)==base.parameter_hash==hv.loc[slot].parameter_hash==u.parameter_hash==Q['hashes'][slot-3]
        assert vec(x)==vec(params(m['samples'][slot-3]))
        rows.append(dict(**u.to_dict(),history_job=base.job_id,power_mW=base.power_mW,op_ok=base.op_ok,upper_mV=base.upper_mV))
        ref,ps=a.frequency(x,FREQ)
        h=physical(torch.tensor(norm(x))).detach().numpy()
        api=a.api(T)(torch.tensor(x[None]),FREQ)['H_complex'][0].detach().numpy()
        err=max(abs(h-ref));apierr=max(abs(h-api))
        assert max(err,apierr)<1e-9 and max(ps.real)<0
        mc.append(dict(slot=slot,tf_max=err,api_max=apierr,**poles(a.pair(x))))
    dump(d,'initial_candidates',rows);dump(d,'model_crosscheck',mc)
    write(d/'model_identity.json',m['model']);write(d/'parameter_bounds.json',SPEC)
    write(d/'controller.json',conf)
    old=get(CV,'streams')
    assert len(old)==100
    arr=[]
    for stream in m['streams']:
        i=stream['seed'];n=stream['length']
        bits,x,w=shared().stream(i)
        assert stream['valid']==([80,4176] if i==CAL else [80,16464] if i==GRAD else [8272,24656])
        assert np.array_equal(x,np.array([-3.,-1.,3.,1.])[2*bits[:,0]+bits[:,1]])
        assert digest(x)==digest(a.tx(i) if i in (CAL,GRAD) else sig.symbols(i,N))
        for j in range(8):
            old_w=source()[1][j] if i==CAL else noise06.white(i,j) if i==GRAD else sig.white(i,j,N)
            prev=old[(old.source==stream['source'])&(old.seed==i)&(old.rep==j)].iloc[0]
            assert digest(x)==prev.symbols and digest(w[j])==digest(old_w)==prev.white
            arr.append(dict(seed=i,rep=j,split=stream['source'],symbols_sha256=digest(x),white_sha256=digest(w[j]),bits_sha256=digest(bits),byte_match=True))
    audit=pd.DataFrame(arr).sort_values(['seed','rep'])
    joint=hashlib.sha256(''.join(f'{q.seed},{q.rep},{q.symbols_sha256},{q.white_sha256}\n' for q in audit.itertuples()).encode('ascii')).hexdigest()
    assert len(audit)==64 and joint==Q['joint']
    dump(d,'shared_data_validation',audit)
    paths=[cf,design,HV/'checksums.sha256',HV/'initial_candidates.csv',CV/'checksums.sha256',ROUTE/'prepare/inputs.json',
       *[CV/k for k in ('circuit_index.csv','streams.csv','paired_draws.csv','one_step_receiver_metrics.csv','r2_failures.csv')],
       *files(SHARED),*ROOT.glob('configs/e1b06*/formal.json'),*ROOT.glob('src/e2e/e1b06*/*.py'),*ROOT.glob('src/e2e/physical/*.py')]
    write(d/'input_manifest.json',dict(joint=joint,shared=m,source_sha={p.relative_to(ROOT.parent).as_posix():sha(p) for p in paths}))
    write(d/'resolved_config.json',dict(Q,r2=conf,ref=C,shared_sha=Q['dataset_sha'],Ps=PS,Pn=PN))
    cpu=subprocess.check_output(['powershell','-NoProfile','-Command','(Get-CimInstance Win32_Processor).Name'],text=True).strip()
    write(d/'environment.json',dict(cpu=cpu,logical=os.cpu_count(),os=platform.platform(),python=sys.version,threads=3,
          packages={n:metadata.version(n) for n in ['numpy','torch','scipy','pandas','numba','pytest','matplotlib']}))
    txt(d/'input_audit.md',f"""# 输入核验通过

历史批次 {CV.name} 与 {HV.name}，路线二 {Q['route2']}。使用共享目录 E1-SHARED-IND4-v1 的 manifest.json，仓库与附件未发现另存的同名 JSON。四组 SI、样本 ID、制造网格、哈希、V2 全部 91 个系数、控制器和频率网格已交叉检查。历史 100 条中只取指定 64 条，联合 SHA-256 为 {joint}。历史内部生成的校准、训练波形和标准正态数组逐字节相同。动态测试直接读取共享文件。初始功耗与 OP 仅引用原始记录。""")
    print('Input gates PASS',joint)

