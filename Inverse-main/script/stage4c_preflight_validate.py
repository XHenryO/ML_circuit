"""Independent offline checks of generated Stage 4C manifests. No simulator use."""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
import stage4c_preflight_generate as gen

OUT=gen.OUT

def rows(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]

def validate():
    cfg=json.loads(gen.CONFIG.read_text(encoding='utf-8'))
    dev=rows(OUT/'development_manifest.jsonl')
    blind=rows(gen.PRIVATE/'blind_manifest.jsonl')
    reserve=rows(gen.PRIVATE/'reserve_manifest.jsonl')
    result=json.loads((OUT/'preflight_results.json').read_text(encoding='utf-8'))
    checks={k:{'passed':0,'failed':0,'failure_uids':[]} for k in
            ('identity','quota','lhs','transform','bounds','stage4b_envelope','mos_geometry','quantization','duplicate','historical','reserve','collision_repair','batch','mapping','hash','blind_isolation')}
    def check(name,ok,uid):
        d=checks[name]; d['passed' if ok else 'failed']+=1
        if not ok and len(d['failure_uids'])<50:d['failure_uids'].append(uid)
    bytop={x['topology']:x for x in cfg['topologies']}
    bygroup={(x['topology'],g['name']):g for x in cfg['topologies'] for g in x['groups']}
    source=json.loads(gen.PUBLIC_PLAN.read_text(encoding='utf-8'))
    source_groups={(x['topology'],g['name']):g for x in source['topologies'] for g in x['sampling_groups']}
    topology_specs={x['topology']:{p['field']:p for p in json.loads((gen.BASE/x['topology']/'stage4b/topology.json').read_text(encoding='utf-8'))['parameters']} for x in cfg['topologies']}
    count=Counter((r['topology'],r['group'],r['split']) for r in dev+blind)
    seen=defaultdict(set); hist={}
    for tp in cfg['topologies']:
        top=tp['topology']; fields=list(tp['groups'][0]['parameter_bounds'])
        hist[top],_=gen.historical(top,fields)
        for g in tp['groups']:
            for split,expect in [('development',g['development_count']),('blind',g['blind_count'])]:
                check('quota',count[top,g['name'],split]==expect,f'{top}/{g["name"]}/{split}')
    batches=Counter((r['topology'],r['split'],r['batch_id']) for r in dev+blind)
    for t in bytop:
        for split,expected in [('development',9),('blind',1)]:
            bs=[v for (top,sp,_),v in batches.items() if top==t and sp==split]
            check('batch',len(bs)==expected and all(v==500 for v in bs),f'{t}/{split}')
    for ix,r in enumerate(dev+blind):
        uid=r['uid']; top=r['topology']; g=bygroup.get((top,r['group']))
        check('identity',g is not None and r['split'] in ('development','blind') and r['candidate_id'] in uid,uid)
        if g is None: continue
        fields=list(g['parameter_bounds']); n=g['development_count'] if r['split']=='development' else g['blind_count']
        p=r['parameters_si']; pre=r['prequant_si']; u=r['lhs_u']; strata=r['lhs_strata']
        check('lhs',all(0<=u[f]<1 and int(math.floor(u[f]*n))==strata[f] for f in fields),uid)
        transform=True; bounds=True; quant=True
        for f in fields:
            s=g['parameter_bounds'][f]; lo=s['lower']; hi=s['upper']
            expect=lo+u[f]*(hi-lo) if s['distribution']=='linear' else math.exp(math.log(lo)+u[f]*(math.log(hi)-math.log(lo)))
            transform &= math.isclose(pre[f],expect,rel_tol=1e-12)
            bounds &= lo-1e-20<=p[f]<=hi+1e-20
            if f in gen.GEOM:
                step=gen.GEOM[f]; q=min(hi,max(lo,lo+round((pre[f]-lo)/step)*step))
                quant &= math.isclose(p[f],q,abs_tol=1e-20,rel_tol=1e-12)
            else: quant &= math.isclose(pre[f],p[f],rel_tol=1e-14)
        check('transform',transform,uid);check('bounds',bounds,uid);check('quantization',quant,uid)
        envelope=all(g['parameter_bounds'][f]==source_groups[top,g['name']]['parameter_bounds'][f] for f in fields)
        check('stage4b_envelope',envelope,uid)
        geo=all(topology_specs[top][f]['min']-1e-20<=p[f]<=topology_specs[top][f]['max']+1e-20 for f in fields if f in gen.GEOM)
        check('mos_geometry',geo,uid)
        k=gen.key(p,fields)
        check('duplicate',k not in seen[top],uid)
        seen[top].add(k)
        check('historical',k not in hist[top],uid)
        check('hash',r['config_sha256']==gen.filehash(gen.CONFIG) and r['sampler_version']==gen.VERSION,uid)
        check('blind_isolation',(r['split']=='blind')==(ix>=len(dev)),uid)
    # Verify full one-stratum-per-coordinate condition for every generated split.
    strata_count=0
    for (top,group,split),n in count.items():
        subset=[r for r in dev+blind if (r['topology'],r['group'],r['split'])==(top,group,split)]
        for f in bygroup[top,group]['parameter_bounds']:
            check('lhs',sorted(r['lhs_strata'][f] for r in subset)==list(range(n)),f'{top}/{group}/{split}/{f}')
            strata_count+=1
    for x in result['groups']:
        check('mapping',not x['mapping_errors'],x['topology'])
    check('hash',gen.filehash(OUT/'development_manifest.jsonl')==result['development_sha256'],'development_manifest')
    check('hash',gen.filehash(gen.PRIVATE/'blind_manifest.jsonl')==result['blind_sha256'],'blind_manifest')
    check('identity',len(dev)==18000 and len(blind)==2000,'all_candidates')
    check('blind_isolation',all('private_blind' not in str(p) for p in [OUT/'development_manifest.jsonl']),'development_manifest')
    check('reserve',len(reserve)==result['reserve_unscheduled_count'] and gen.filehash(gen.PRIVATE/'reserve_manifest.jsonl')==result['reserve_sha256'],'reserve_manifest')
    for r in reserve:
        top=r['topology']; fields=list(bygroup[top,r['group']]['parameter_bounds']); k=gen.key(r['parameters_si'],fields)
        ok=(k not in seen[top] and k not in hist[top] and r['batch_id']=='unscheduled_reserve'
            and r['reserve_for'] in ('development','blind')
            and r['reserve_order_within_split']==(r['group_index']+1)//2)
        check('reserve',ok,r['uid']); seen[top].add(k)
    # Force one known collision without touching the delivered manifests.
    sample=bytop['SD-CTLE']['groups'][0]; seed=sample['development_seed']
    initial,_=gen.sample_group('SD-CTLE',sample,'development',seed,set(),set(),gen.filehash(gen.CONFIG))
    fields=list(sample['parameter_bounds'])
    forced={gen.key(initial[0]['parameters_si'],fields)}
    a,ca=gen.sample_group('SD-CTLE',sample,'development',seed,set(),forced,gen.filehash(gen.CONFIG))
    b,cb=gen.sample_group('SD-CTLE',sample,'development',seed,set(),forced,gen.filehash(gen.CONFIG))
    check('collision_repair',len(a)==sample['development_count'] and ca['historical']>=1 and gen.digest(gen.render(a))==gen.digest(gen.render(b)),
          'SD-CTLE/global_lhs/synthetic_collision')
    check_status='PASS' if all(not v['failed'] for v in checks.values()) else 'FAIL'
    status='STATIC_PASS_PENDING_RESEARCH_REVIEW' if check_status=='PASS' else 'FAIL'
    report={'status':status,'offline_checks_status':check_status,'checks':checks,'candidate_count':len(dev)+len(blind),
      'development_count':len(dev),'blind_count':len(blind),'lhs_strata_vectors_checked':strata_count,
      'reserve_unscheduled_count':len(reserve),
      'synthetic_collision_test':{'trigger':'first SD development candidate inserted into temporary history',
                                  'historical_collisions':ca['historical'],'same_manifest_on_repeat':gen.digest(gen.render(a))==gen.digest(gen.render(b))},
      'limitations':['MOS geometry checked against Stage 4B topology bounds, not independent PDK signoff',
                     'Static template binding does not establish Spectre success'],
      'spectre_executed':False}
    gen.dump(OUT/'validation_report.json',report)
    print(json.dumps({'status':status,'checks':{k:(v['passed'],v['failed']) for k,v in checks.items()}},ensure_ascii=False))
    if check_status!='PASS':raise SystemExit(1)

if __name__=='__main__':validate()
