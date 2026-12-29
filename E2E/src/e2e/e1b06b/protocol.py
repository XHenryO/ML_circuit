from .common import *
def plan(r,d):
    c=config()
    ids=sum([c[k] for k in ['history','development','test','confirm']],[])
    assert len(ids)==len(set(ids)) and c['sps']==8 and c['baud']==56e9
    write(d/'plan.json',dict(c,representatives=REP,history_id=AID))
    for p in DOC.glob('*.md'):shutil.copyfile(p,d/p.name)

