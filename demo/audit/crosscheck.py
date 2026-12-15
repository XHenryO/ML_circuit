"""Additional provenance, portability and compatibility probes. No training."""
from audit_step25 import *
import tempfile,zipfile,shutil,runpy
sys.path.insert(0,str(D))
import torch,preprocess
from utils.data_utils import masked_mse_loss
from torch_geometric.loader import DataLoader
out={}
p=I/'dataset/setup/stage4'
tsvs=sorted(f for t in T for stage in ['stage4a','stage4b'] for f in (p/t/stage).rglob('ac.tsv'))
z=np.load(R/'SD-CTLE/ac_response.npz')
h=z['H_real']+1j*z['H_imag']
df=read(R/'SD-CTLE/dataset.csv')
loc=dict(zip(df.sample_id,df.index))
diff=[];grid=[]
for f in tsvs:
    key=f.parent.name
    row=loc[key]
    params=j(f.parent/'parameters.json')
    assert key==params.pop('sample_id')
    spec=j(f.parents[2]/'topology.json')
    line=next(u for u in (f.parent/'input.scs').read_text().splitlines() if u.startswith('parameters '))
    fields={k:float(v) for k,v in re.findall(r'(\w+)=(\S+)',line)}
    for k,v in y(R/'SD-CTLE/values.yaml').items():assert fields[k]==v
    for item in spec['parameters']:
        k=item['field']
        assert params[k]==fields[item['netlist']]==float(df[k][row])
    a=np.loadtxt(f)
    assert a.shape==(1201,12)
    grid.append(abs(a[:,0::3]/z['frequency'][:,None]-1).max())
    vp,vn,op,on=(a[:,1::3]+1j*a[:,2::3]).T
    diff.append(abs((op-on)/(vp-vn)-h[row]).max())
assert max(grid)<1e-8 and max(diff)<1e-12
out['ports']=dict(count=len(diff),max_grid_relative=max(grid),max_h=max(diff),first=tsvs[0].parent.name,last=tsvs[-1].parent.name)
out['counts']={};out['files_with_machine_path']=[]
for a in [F/'dataset',R]:
    out['counts'][a.parent.name]={k:len(list(a.rglob(k))) for k in ['graph.json','values.yaml','netlist','dataset.csv','*.pt']}
for path in [*D.glob('*.py'),D/'config.yaml',*(D/'tests').glob('*.py'),*(D/'models').glob('*.py'),*(D/'utils').glob('*.py'),*(D/'data_modules').glob('*.py'),*R.rglob('*')]:
    if path.is_dir():continue
    if path.suffix in ['.pt','.npz']:
        with zipfile.ZipFile(path) as f:
            b=b'\n'.join(f.read(k) for k in f.namelist() if k.endswith(('.pkl','sample_ids.npy')) or path.name=='data_splits.npz')
    else:b=path.read_bytes()
    if re.search(rb'(?i)(?:[cd]:[\\/]|/home/|/Users/|XHenry|os\.chdir)',b):out['files_with_machine_path'].append(path.relative_to(D).as_posix())
# Isolate unmodified bundles without source/reference directories or training CSV sidecars.
with tempfile.TemporaryDirectory(dir=A) as td:
    folder=Path(td)
    keep={'manifest.json','sample_index.csv','data_splits.npz'}
    for kind in ['mlp','gnn']:
        m=kind+'_config.json';keep.add(m);keep.update(j(R/m)['files'])
    for k in keep:
        (folder/k).parent.mkdir(exist_ok=True)
        shutil.copyfile(R/k,folder/k)
    checks=[]
    for kind in ['mlp','gnn']:
        sets,sc,meta=preprocess.load_bundle(kind,folder)
        checks.append([kind,len(sets['train'])])
    out['without_splits_csv']=checks
    original=runpy.run_path(str(F/'train/loss.py'))['masked_mse_loss']
    batch=next(iter(DataLoader(sets['train'],batch_size=16)))
    from models.circuit_gnn import CircuitGNN
    torch.set_num_threads(2);torch.manual_seed(42)
    model=CircuitGNN(256,200,y(folder/'param_templates.yaml'),y(folder/'str_params_templates.yaml')).eval()
    with torch.no_grad():
        pred=model(batch)
        out['real_batch_losses']=[fn(pred,batch.y_normalized,batch.performance_mask).item() for fn in (original,masked_mse_loss)]
        out['zero_target_loss']=[fn(torch.ones(1),torch.zeros(1),torch.ones(1)).item() for fn in (original,masked_mse_loss)]
    assert np.isclose(*out['real_batch_losses'])
    assert out['zero_target_loss']==[0,1]
    for k in ['mlp','gnn']:
        path=folder/f'performance_scaler_{k}.pkl'
        # Test actual mismatches on a newly created second temporary clone, leaving first copy unchanged.
        with tempfile.TemporaryDirectory(dir=A) as other:
            alt=Path(other)
            for name in keep:
                (alt/name).parent.mkdir(exist_ok=True)
                if name==path.name:(alt/name).write_bytes(b'invalid')
                else:shutil.copyfile(folder/name,alt/name)
            try:preprocess.load_bundle(k,alt)
            except ValueError as e:out['corrupt_'+k]=str(e)
            else:raise AssertionError
print(out)
if (O/'crosscheck.json').exists():save(f'crosscheck-{time.time_ns()}.json',out)
else:save('crosscheck.json',out)
