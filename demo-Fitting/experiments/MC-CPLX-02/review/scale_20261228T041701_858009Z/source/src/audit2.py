from common2 import *
import zipfile
def audit2(R):
    Q,_=paths(R)
    Q.mkdir(exist_ok=True,parents=True)
    mm=read(ABC/'manifest.json')
    assert mm['version']=='ctle-4abc-development-1' and mm['rows']==38000 and mm['historical_manifest_sha']==sha(D/'manifest.json')
    m=read(Q1/'experiment_manifest.json')
    pinned={}
    def pin(p,expect=None):
        h=sha(p)
        if expect:assert h==expect,p
        pinned[p.relative_to(REPO).as_posix()]=h
    for k,h in m['files'].items():pin(REPO/k,h)
    for k,h in m['code'].items():pin(PRE/k,h)
    for line in (Q1/'checksums.sha256').read_text().splitlines():
        h,k=line.split('  ',1)
        pin(Q1/k,h)
    for p in [Q1/'checksums.sha256',PRE/'README.md',PRE/'models/V2/registry.json',PRE/'index/experiments.json',ABC/'manifest.json',ABC/'data_splits.npz',REPO/'Inverse-main/reports/stage4c_acceptance/audit_report.md']:pin(p)
    assert OLD in read(PRE/'index/experiments.json')
    for k,h in mm['files'].items():pin(ABC/k,h)
    sp=np.load(ABC/'data_splits.npz')
    assert str(sp['manifest_sha'])==sha(ABC/'manifest.json')
    b0=csv(ABC/'splits.csv').set_index('uid',verify_integrity=True)
    idx=csv(ABC/'sample_index.csv').set_index('uid',verify_integrity=True)
    assert b0.duplicate_group.is_unique and len(b0)==38000 and b0.ac_valid.all() and b0.numeric_op_pass.dtype==bool
    for col in idx.columns:assert idx.loc[b0.index,col].equals(b0[col]),col
    for k,v in b0.groupby('split'):assert np.array_equal(sp[k][v.position],v.global_row)
    allb=[];summary=[];dist=[];counts=[];ref=[];freq=None;groups=[]
    for t in REG:
        sub=R/t;sub.mkdir(exist_ok=True)
        folder=ABC/t;order=REG[t]['order'];design=read(folder/'design.json')
        for p in [folder/'netlist',H/t/'candidates.json',PRE/'runs'/OLD/t/'A4/seed42/best_validation.json']:pin(p)
        for k in ['parameters','order','ports','response_definition','template_sha256','fixed']:
            assert design[k]==read(D/t/'design.json')[k],k
        assert design['order']==order and sha(folder/'template.scs')==design['template_sha256']
        assert sha(folder/'netlist')==sha(D/t/'netlist') and sha(folder/'values.yaml')==sha(D/t/'values.yaml')
        ac=folder/'ac_response.npz'
        assert zipfile.is_zipfile(ac)
        f,r,ids=raw(t)
        if freq is not None:assert np.array_equal(f,freq)
        freq=f
        assert r.shape==(9500,1201) and np.isfinite(r).all() and abs(r).min()>0
        assert len(set(ids))==9500 and set(ids)==set(b0[b0.topology==t].index)
        b=b0.loc[ids].reset_index()
        assert b.merged_row.eq(np.arange(len(b))).all()
        assert b.stage.value_counts().to_dict()=={'4A':1000,'4B':4000,'4C':4500}
        assert b.split.value_counts().to_dict()==dict(train=7600,val=950,test=950)
        assert b.numeric_op_pass.sum()==mm['topologies'][t]['numeric_op_pass']
        def aligned(k):
            v=csv(folder/k).set_index('uid',verify_integrity=True)
            assert set(v.index)==set(ids)
            return v.loc[ids].reset_index()
        par=aligned('dataset.csv');op=aligned('op_data.csv')
        for k in ['sample_id','topology','stage','source','merged_row','npz_row','numeric_op_pass','sampling_group','global_row','response_exact_key','duplicate_group']:assert b[k].equals(par[k]),k
        assert b.sample_id.equals(op.sample_id) and b.sample_id.is_unique and b.response_exact_key.is_unique
        assert all(f"{t}|{a.stage}|{a.source.removeprefix('dataset/setup/').removesuffix('/ac_response.npz')}|{a.sample_id}"==a.uid for a in b.itertuples())
        for s,y in b.groupby('source'):assert np.array_equal(np.sort(y.npz_row),np.arange(len(y)))
        nc=par[par.stage=='4C']
        assert nc.published_split.eq('development').all() and nc.frozen_uid.equals(nc.actual_uid)
        mos=csv(folder/'mos_op.csv')
        assert not mos.duplicated(['uid','device_name']).any() and len(mos)==9500*(4 if t=='CTLE-Path' else 2)
        for device,y in mos.groupby('device_name'):
            assert y.set_index('uid').loc[ids,'sample_id'].tolist()==b.sample_id.tolist()
            assert np.isfinite(y['gm_s gds_s cgs_f cgd_f cdb_f'.split()]).all().all()
        b[order]=par[order]
        for k in ['lf_gain_db','peak_gain_db','peak_frequency_hz','peaking_db','post_peak_3db_frequency_hz']:b[k]=par[k]
        b['drop_v']=b.rl_ohm*(b.ibias_a+(b.ibiass_a/2 if t=='CTLE-Path' else 0))
        assert np.allclose(op.vdd_v,.9) and np.allclose(op.vout_p_v,.9-b.drop_v,atol=1e-5)
        b['vout_v']=op.vout_p_v
        b['domain']=np.where(b.stage=='4C','C','AB')
        x=b[order].values
        lo,hi=bounds(t,b)
        assert np.isfinite(x).all() and not b[order].duplicated().any()
        assert (x>=lo*(1-1e-10)).all() and (x<=hi*(1+1e-10)).all()
        b['margin']=np.minimum((x-lo)/(hi-lo),(hi-x)/(hi-lo)).min(1)
        b['boundary']=b.margin<.01
        for j,a in enumerate(design['parameters']):
            if a.get('step'):assert abs(x[:,j]/a['step']-np.rint(x[:,j]/a['step'])).max()<1e-6
        old,xx,ff,rr,zz=load(t)
        ii=b.set_index('uid').index.get_indexer(old.uid)
        assert (ii>=0).all() and np.array_equal(f,ff) and np.array_equal(r[ii],rr) and np.array_equal(x[ii],xx)
        for k in ['split','stage','numeric_op_pass','sample_id','sampling_group']:assert b.loc[ii,k].tolist()==old[k].tolist()
        with np.load(ac) as blob:
            for key in ['magnitude_db','phase_deg']:assert np.array_equal(blob[key][ii],zz[key])
            dm=abs(20*np.log10(abs(r))-blob['magnitude_db']).max()
            dp=abs((np.angle(r,deg=True)-blob['phase_deg']+180)%360-180).max()
            assert dm<1e-9 and dp<1e-9,(dm,dp)
        v=read(H/t/'candidates.json')
        sd=t=='SD-CTLE';cut=v['threshold' if sd else 'cut']
        b['difficulty']='Regular';b.loc[ii,'difficulty']=old.difficulty.tolist()
        c0=T.tensor(v['theta']['C0' if sd else '0'],dtype=T.float64)
        cc=b.index[b.domain=='C'].to_numpy()
        pred=M.sd.evaluate(T.tensor(x[cc]),T.tensor(f),c0,'C0') if sd else M.three.evaluate(T.tensor(x[cc]),T.tensor(f),c0,0)
        c_err=e1.rms(pred.numpy()-20*np.log10(abs(r[cc])))
        assert np.isfinite(c_err).all()
        b.loc[cc,'difficulty']=np.where(c_err>cut,'Difficult','Regular')
        b.loc[cc,'C0_error']=c_err
        if t=='CTLE-Path':
            main,aux=M.three.parts(T.tensor(x),v1(t),6)
            u=2/x[:,5];g=main[0].numpy()*u/(u+main[0].numpy()+main[1].numpy());a=aux[0].numpy()
            b['cancel_ratio']=abs(g-a)/(g+a)
            np.testing.assert_allclose(b.cancel_ratio.values[ii],old.cancel_ratio,atol=1e-12)
        sets,p5=design_sets(t,b,x)
        save(sub/'common_prior.json',dict(theta=p5.tolist(),uid_sha=uidsha(b.loc[sets['shared_OP'],'uid'])))
        for k,ix in sets.items():
            for (stage,sg),h in b.loc[ix].groupby(['stage','sampling_group']):
                groups.append(dict(topology=t,subset=k,stage=stage,sampling_group=sg,n=len(h),fraction=len(h)/len(ix)))
        table(sub/'designs.csv',b)
        allb.append(b)
        for level in ['stage','domain']:
            for k,z in b.groupby(level):
                for col in order+['lf_gain_db','peak_gain_db','peak_frequency_hz','peaking_db','drop_v','margin']:
                    v=z[col]
                    dist.append(dict(topology=t,stage=k,field=col,minimum=v.min(),maximum=v.max(),mean=v.mean(),p05=v.quantile(.05),median=v.median(),p95=v.quantile(.95)))
                summary.append(dict(topology=t,stage=k,n=len(z),train=(z.split=='train').sum(),val=(z.split=='val').sum(),test=(z.split=='test').sum(),op_pass=z.numeric_op_pass.sum(),op_fail=(~z.numeric_op_pass).sum(),boundary_pct=100*z.boundary.mean(),difficult=(z.difficulty=='Difficult').sum(),invalid=(~z.ac_valid).sum(),near_zero=int((abs(r[z.index]).min(1)<1e-8).sum()),peak_review=z.peak_tie_review.sum(),cut=cut,db_delta=dm,phase_delta=dp,bytes=ac.stat().st_size))
        for (st,k),z in b.groupby(['stage','sampling_group']):
            counts.append(dict(topology=t,stage=st,sampling_group=k,n=len(z),train=(z.split=='train').sum(),val=(z.split=='val').sum(),test=(z.split=='test').sum(),op_pass=z.numeric_op_pass.sum()))
        print('UID PASS',t,len(b),len(sets['shared_OP']),dm,dp,flush=True)
        del rr,r,pred,mos
    z=pd.concat(allb,ignore_index=True)
    assert len(z[z.sample_id.isin(TRACK)])==len(TRACK) and z.uid.is_unique
    for k,obj in dict(split_manifest=z,dataset_summary=summary,dataset_distribution=dist,sampling_groups=counts,subsets=groups).items():table(Q/(k+'.csv'),obj)
    (Q/'input_audit.md').write_text('# ABC 数据审计 · 通过\n\n正式 ctle-4abc-development-1 逐拓扑核查 4A 1000、4B 4000、4C 4500 条。只取正式开发发布，盲测每拓扑计划 500，来源验收标为 NOT_RUN，未接触盲测样本。无缺少的开发标签。\n\n依据 demo/dataset_4abc/manifest.json 核查全部文件哈希、二进制解压及 1201 点实虚部、幅度和相位。完整 UID 关联 splits、sample_index、data_splits、参数表、OP、MOS、AC 和历史评价，逐组核查 SI 边界与网格。模板、网表、偏置、负载和差分端口与历史相同。共 38000 个独立 UID，无重复设计或跨集重复组。原 AB 参数、H_real、H_imag、magnitude_db、phase_deg 在 UID 对齐后逐值相同，划分未变。保留峰顶并列复核标记和所有 OP Fail。无效截止频率只按该字段缺测。\n\n参数极值和分位数见 [分布表](dataset_distribution.csv)，样本和 OP 统计见 [阶段表](dataset_summary.csv)，各组配额见 [采样组](sampling_groups.csv)。4C 包含定向采样，不能假设与 AB 同分布。边界定义为任一参数距组边界小于区间的 1%。困难分类保留历史 AB 标签，C 由原 C0 与原折外 P90 分类。Path 抵消比由 V1 主路 gm·U/(U+gm+gds) 与辅助 gm 的绝对差除以和，U=2/Rs。已复核原 5000 个标签。\n','utf8')
    atomic(R/'audit.json',dict(at=now(),files=pinned,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),sources=code(),python=sys.version,torch=T.__version__,gpu=T.cuda.get_device_name() if T.cuda.is_available() else None,platform=platform.platform(),split_sha=sha(Q/'split_manifest.csv'),design_files={t:sha(R/t/'designs.csv') for t in REG}))
