from .noise import *
def init(r):
    logs={}
    def pin(p,source,purpose,required=True,digest=None):
        k=p.relative_to(ROOT.parent).as_posix()
        h=sha(p) if p.is_file() else ''
        status='missing' if not h else 'different' if digest and h!=digest else 'OK'
        logs[k]=dict(path=k,source=source,purpose=purpose,size=p.stat().st_size if h else 0,sha256=h,required=required,status=status)
        if required:must(status=='OK',k+' '+status)
    for arm,v in ARMS.items():
        name,rev,rc=N['arms'][arm]
        home=HR if arm=='05' else CR
        assert name==home.name==v.name
        pin(v/'checksums.sha256',arm,'sealed review',digest=rev)
        pin(home/'review_receipt.json',arm,'receipt',digest=rc)
        for x in read(home/'review_receipt.json')['files']:
            p=v/x['path']
            pin(p,arm,'sealed history / '+p.stem,True,x['sha256'])
        verify(v)
        for part in ('trajectories','checkpoints','returns','evaluation'):
            verify_stage(home,part)
            pin(home/part/'checksums.sha256',arm,'stage evidence')
        assert read(v/'experiment_manifest.json')['run_id']==name
    for k,h in read(HV/'inputs.json').items():
        deploy=k.startswith('Inverse-main/')
        pin(ROOT.parent/k,'05','execution-only archive' if deploy else 'inherited dependency',not deploy,h)
    for row in get(HV,'source_manifest').itertuples():
        pin(ROOT/row.path,'05','inherited code',digest=row.sha256)
    pin(D2/T/'coefficients.json','V2','C6 A4 epoch 3',digest=N['coef'])
    assert N['model']==H['model']['run_id'] and H['model']['epoch']==3 and T==N['topology']
    assert B['baud']==N['baud'] and B['sps']==8 and B['channel_GHz']==20
    for p in [CFG,DOC/'protocol.md',SRC/'noise.py',SRC/'common.py',SRC/'audit.py',ROOT/'e1b06a.py']:
        pin(p,'06A','frozen protocol / code')
    m=read(HV/'experiment_manifest.json')
    assert m['parent_run_id']==CR.name and m['registered']==COHORTS
    for k,h in m['streams'].items():assert hash_stream(a.sequence(int(k),int(int(k)!=CAL)))==h
    jobs=get(HV,'spectre_job_manifest')
    assert len(jobs)==92 and jobs.job_id.nunique()==86 and jobs.parameter_hash.nunique()==86
    assert set(jobs.status)=={'SUCCEEDED'} and set(jobs.points)=={1201}
    op=get(HV,'spectre_op_data').set_index(['design','candidate_uid'],verify_integrity=True)
    assert op.op_ok.all() and np.isfinite(op.select_dtypes('number')).all().all()
    jobs=jobs.set_index(['design','candidate_uid'],verify_integrity=True)
    states=both()
    assert len(states)==612 and not states.duplicated(IX).any()
    assert np.isfinite(states[ORDER+['train_mse']]).all().all()
    for row in states.to_dict('records'):
        assert legal(sample(row)) and param_hash(sample(row))==row['parameter_hash']
        assert row['sample_id']==B['anchors'][row['slot']-1]
        assert row['candidate_uid']==cid(row['slot'],row['iteration'])
    tables=[]
    for k in ['model_c_frequency','spectre_frequency']:
        t=get(HV,k)
        assert len(t)==92*1201 and np.isfinite(t.select_dtypes('number')).all().all()
        tables.append({idx:g for idx,g in t.groupby(['design','candidate_uid'])})
    ix=states.set_index(['design','candidate_uid'])
    checks=[];spec=[];compact={}
    for key,row in jobs.iterrows():
        arm,c=key;si=sample(row)
        assert c in MATRIX and vec(si)==vec(sample(ix.loc[key]))
        rec=read(HV/'spectre_receipts'/arm/(c+'.json'))
        assert rec['job_id']==row.job_id and rec['topology']==T and rec['parameters']==vec(si)
        assert rec['deck_sha256']==row.deck_sha256 and rec['parameter_hash']==param_hash(si)
        assert row.power_w==op.loc[key,'p_vdd_w'] and row.power_w>0
        home=origin(dict(source=row.source),HR)
        raw=home/'spectre/raw'/c
        for k,h in rec['sha256'].items():pin(raw/k,home.name,'verified raw '+k,True,h)
        ports=np.loadtxt(raw/'ac.tsv').reshape(1201,4,3)
        ip,im,oplus,ominus=(ports[:,:,1]+1j*ports[:,:,2]).T
        h=(oplus-ominus)/(ip-im)
        dc=dict(line.split() for line in (raw/'dc.tsv').read_text().splitlines() if line.strip())
        assert abs(-float(dc['vdd_v'])*float(dc['i_vdd_a'])-row.power_w)<1e-14
        pred,poles=a.frequency(si,FREQ)
        for tb,check_h in zip(tables,[pred,h]):
            g=tb[key]
            assert len(g)==1201 and set(g.job_id)=={row.job_id}
            np.testing.assert_array_equal(g.frequency_hz,FREQ)
            np.testing.assert_allclose(check_h,g.H_real+1j*g.H_imag,rtol=1e-12,atol=1e-14)
        assert np.all(np.diff(FREQ)>0) and h[0].real<0 and np.isfinite(h).all()
        if row.iteration==0:
            assert jobs.loc[('04C',c),'job_id']==jobs.loc[('05',c),'job_id']
        checks.append(dict(design=arm,candidate_uid=c,slot=row.slot,iteration=row.iteration,job_id=row.job_id,
            sample_id=row.sample_id,parameter_hash=row.parameter_hash,**vec(si),**{k:op.loc[key,k] for k in
            ['vout_cm_v','upper_mV','power_mW','min_margin_mV','op_ok']},**spectrum_stats(h),peaking_db=20*np.log10(max(abs(h))/abs(h[0]))))
        if row.job_id not in compact:
            compact[row.job_id]=True
            spec.append(pd.DataFrame(dict(job_id=row.job_id,frequency_hz=FREQ,H_real=h.real,H_imag=h.imag)))
    assert len(spec)==86
    ps,y=reference()
    assert N['power_ref'] not in map(int,m['streams']) and 0<ps<5
    with stage(r,'manifest') as d:
        dump(d,'circuit_index',checks)
        dump(d,'input_audit',list(logs.values()))
        dump(d,'ac_compact',pd.concat(spec))
        shutil.copyfile(HV/'model_transfer_function.csv',d/'model_transfer_function.csv')
        write(d/'inputs.json',{k:w['sha256'] for k,w in logs.items() if w['required']})
        write(d/'resolved_config.json',dict(N,conditions=B,model_registry=H['model'],cohorts=COHORTS,groups=GROUPS))
        write(d/'experiment_manifest.json',dict(run_id=r.name,created=now(),parents=N['arms'],model=N['model'],streams=m['streams'],
             git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),Ps=ps,signal_rms=ps**.5,
             ref_symbols_hash=hash_stream(a.sequence(N['power_ref'],1)),ref_wave_hash=hash_stream(y),
             python=sys.version,platform=platform.platform(),packages={k:metadata.version(k) for k in ['numpy','scipy','torch','numba','pandas','matplotlib','markdown','pytest']}))
        delta=[k for k,x in logs.items() if x['status']!='OK']
        txt(d,'input_audit.md',f"""# 只读输入审计

仅锁定 {CR.name}、{HR.name}。排除 E1B05_20261229T080941Z_3c78d 及所有未封存草稿。校验历史清单及收据、实际系数、原始 AC 三组文件、DC 供电和 OP、连接路径、代码与码型。两代 612 行，参数 SI、频率 Hz、直流 W 或 mW、归一化信号单位。参数和复频响均有限，稳定性与频轴检查通过。92 点对应 86 个作业，六个初始参数和原始作业一一相同。P3 再从差分端口重建，P2 对冻结的实际模型交叉检查。无需部署环境。只记录并忽略非必要的部署差异。

登记文件 {len(logs)} 个。缺失或不同摘要为 {delta or '无'}。相对路径以仓库根为准。见 input_audit.csv。原始参考序列 40801 经 20 GHz 信道后的去均值功率 {ps:.12g}，按全部八相统计。""")
    print('Audit',len(logs),delta,ps,flush=True)

