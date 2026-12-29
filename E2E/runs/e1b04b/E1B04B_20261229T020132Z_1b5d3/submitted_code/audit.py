from .common import *
from ..e1b04a.audit import audit as prior_audit
import importlib.metadata

def audit(r):
    d=r/'manifest'
    d.mkdir()
    health=worker_check()
    write(d/'initial_health.json',health)
    inputs=prior_audit()
    for folder,h in zip([OLD,PRE,OLD/'A3_checks'],B['prior_sha']):
        check(folder/'checksums.sha256',h)
        verify(folder)
        for f in folder.rglob('*'):
            if f.is_file(): inputs[f.relative_to(ROOT.parent).as_posix()]=sha(f)
    for k,h in read(OLD/'review_code.json').items():
        check(SRC.parent/'e1b04a'/k,h)
    for p in (ROOT/'runs/e1b04a'/OLD.name/'logs').glob('*.json'):
        for k,h in read(p)['signatures'].items():check(ROOT/k,h)
    check(D2/T/'coefficients.json',B['coef'])
    check(RELEASE,B['release'])
    release=read(RELEASE)
    must(release['version']==B['worker'],'version')
    for k,p in release['source'].items():
        check(INV/p,release['sha256'][k])
        inputs[p]=sha(INV/p)
    hand=INV/'infra/handoff'
    skill_hashes={}
    for line in (hand/'SHA256SUMS.txt').read_text('utf8').splitlines():
        h,k=line.split('  ')
        check(hand/k,h)
        if k.startswith('ctle-spectre/'):
            key=k.split('/',1)[1]
            check(SKILL/key,h)
            skill_hashes[key]=h
    sys.path.insert(0,str(CLI.parent))
    import ctle_protocol as proto
    from spectre import RELEASE as code
    assert proto.VERSION==B['worker'] and proto.PROTOCOL==2 and code==sha(RELEASE)
    assert (INFRA/'configs/share.id').read_text().strip()==proto.SENTINEL
    assert B['topology']==T and B['channel_GHz']==a.FC and B['sps']==a.S and B['baud']==a.RS
    assert B['period']==a.C['period'] and B['valid']==a.C['valid']
    assert list(proto.LIMITS)==ORDER and SPEC==read(OLD/'resolved_config.json')['parameters']
    assert all(proto.LIMITS[p['field']]==(p['min'],p['max'],p.get('step')) for p in SPEC)
    for f in [CFG,DOC/'protocol.md',RELEASE,INFRA/'configs/share.id',*list((SRC.parent/'e1b04a').glob('*.py'))]:
        inputs[f.relative_to(ROOT.parent).as_posix()]=sha(f)
    for k in ('model_registry.json','initial_candidates.csv'):
        shutil.copyfile(OLD/k,d/k)
    initial=csv(d/'initial_candidates.csv')
    assert initial.sample_id.tolist()==B['anchors'] and initial.slot.tolist()==list(range(1,7))
    assert initial.difficulty.tolist()==['Regular']*4+['Difficult']*2
    assert initial.initial_category.tolist()==['Ordinary']*2+['Excellent']*2+['Difficult_or_Boundary']*2
    db=csv(DB/'dataset.csv').set_index('uid')
    frozen=csv(OLD/'candidate_parameters.csv').set_index('candidate_uid')
    decks=csv(PRE/'spectre_status.csv').set_index('candidate_uid')
    for q in initial.to_dict('records'):
        x=sample(q)
        assert legal(x) and np.array_equal(x,sample(db.loc[q['uid']]))
        for j in (0,1):
            k=hist(q['slot'],j)
            p=frozen.loc[k]
            assert p.anchor_uid==q['uid'] and deck(vec(sample(p)))==decks.loc[k,'deck_sha256']
            if j==0:assert np.array_equal(sample(p),x)
    assert np.allclose(FREQ,np.logspace(5,11,1201),rtol=1e-10,atol=0)
    assert len(set(TEST+PAST+[CAL,GRAD]))==8
    streams={str(k):hashlib.sha256(stream(k).astype('<f8').tobytes()).hexdigest() for k in [CAL,GRAD,*PAST,*TEST]}
    assert all(streams[k]==v for k,v in read(OLD/'experiment_manifest.json')['streams'].items())
    write(d/'environment.json',dict(platform=platform.platform(),python=sys.version,packages={k:importlib.metadata.version(k)
        for k in ['torch','numpy','scipy','numba','matplotlib','pandas','pytest','markdown']},skill_sha256=skill_hashes,
        worker=health,protocol=proto.PROTOCOL,release=code,share_verified=True))
    write(d/'resolved_config.json',dict(**B,parameters=SPEC,fixed=DES['fixed'],ports=DES['ports'],baseline=a.C['baseline']))
    write(d/'inputs.json',inputs)
    write(d/'experiment_manifest.json',dict(run_id=r.name,experiment_id=r.name,experiment=B['experiment'],start=now(),
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        generator='PCG64 [seed,split+1,501] uint8 Gray PAM4 v1',streams=streams,coef=B['coef'],inputs_sha256=sha(d/'inputs.json')))
    shutil.copyfile(DOC/'protocol.md',d/'protocol.md')
    (d/'input_audit.md').write_text(f"""# E1-B-04B 输入核对

共 {len(inputs)} 个输入指纹，另核对本机技能与 handoff 清单。项目本地提交号见 experiment_manifest.json。根目录无 README.md，按根 AGENTS、E2E 约定、04A 和服务的 README 执行。实时 2.1.0 发布清单优先，旧 2.0.0 验收额度未使用。

04A A1、A3、A3_checks 逐项复核，含本地 AC 原件。六个 BASE 与原始库 SI 一致。12 个 BASE/NEG 经 2.1 模板离线生成的摘要均与历史网表完全相同。V2 C6 A4 seed42 epoch3 系数为 {B['coef']}。设计、旧实验与技能的 SI 顺序、单位、范围和 W/L 格点一致。未发现阻塞输入缺失。
""",'utf8')
    seal_stage(r,'manifest')
    print(health,flush=True)

