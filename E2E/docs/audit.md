# 两种可复算的检查

## 仅有复核目录

在目标复核目录内启动 Python 3.11 或更高版本。将下段粘贴到解释器中执行，或把脚本保存到复核目录之外再从该目录调用。无需科学计算包。断言失败时应检查原文件，不能直接按现有文件重新生成摘要。此检查覆盖所有文件、证据路径和逐行及汇总错误率，无法恢复训练权重。

```python
from pathlib import Path
import csv, hashlib, json
from collections import defaultdict

def rows(name):
    with Path(name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

expected = {r['path']:r for r in rows('FILES.csv')}
actual = {p.as_posix() for p in Path('.').rglob('*') if p.is_file() and p.name != 'FILES.csv'}
assert set(expected)==actual, sorted(set(expected)^actual)
for name,record in expected.items():
    data = Path(name).read_bytes()
    assert len(data)==int(record['bytes']) and hashlib.sha256(data).hexdigest()==record['sha256'], name
manifest = json.loads(Path('manifest.json').read_text(encoding='utf8'))
for r in manifest['files']:
    assert r['sha256']==expected[r['path']]['sha256']
for r in rows('checks.csv'):
    assert r['evidence'] in expected, r
totals = defaultdict(lambda:[0,0])
def group(r):
    return float(r['fc_ghz']),float(r['snr_ref_db']),r['pattern'],r['method']
for r in rows('metrics.csv'):
    assert int(r['bit_errors'])/int(r['bits'])==float(r['ber'])
    assert int(r['symbol_errors'])/int(r['symbols'])==float(r['ser'])
    total = totals[group(r)]
    total[0] += int(r['bit_errors'])
    total[1] += int(r['bits'])
for r in rows('pooled.csv'):
    n,b = totals.pop(group(r))
    assert n==int(r['bit_errors']) and b==int(r['bits']) and n/b==float(r['ber'])
assert not totals
print('PASS',manifest['run_id'],len(actual)+1,'files')
```

## 本机独立计算

正式命令为 `python e1.py verify RUN_ID --deep`。它重建数据、核对摘要和统计。下面保留本次附加的交叉检查，用于核对原始路径实现。以 E2E 为工作目录，使用同一个 Python 环境，将代码保存到临时目录，例如 tmp/check_local.py 后执行 `python tmp/check_local.py`。只读运行。固定 ID 对应 [本次实验](experiments.md)。

用解析阶跃差分替代离散状态空间系数，补零 FFT 计算低通，普通线性卷积计算均衡输出，独立离散化门限并逐位核对。使用多项式计算复频响，逐一检查 1201 个频点、幅度和相位。复用原 PRBS 发生器，码型本身由 T0 另行检查。

```python
import sys
sys.path.insert(0, 'src')
from pathlib import Path
import csv, json
import numpy as np
from scipy.signal import fftconvolve
from e2e.signals import sequence
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
counts=0
max_eq=max_chain=max_mse=0.
for rid in ["E1-INIT-01-20261226T102153Z-63573a38-158dec","E1-INIT-01-20261226T102251Z-c5794661-8edf08","E1-INIT-01-20261226T152715Z-63573a38-957198","E1-INIT-01-20261226T152823Z-63573a38-c83b00","E1-INIT-01-20261226T152828Z-63573a38-5771e1","E1-INIT-01-20261226T152957Z-63573a38-2137c9","E1-INIT-01-20261226T153001Z-63573a38-ccfa49"]:
    root=Path("runs/e1_initial")/rid
    manifest=read(root/'manifest.json')
    assert manifest['status']=='completed'
    proof=rows(root/'checks/checks.csv')
    assert all((root/v['evidence']).is_file() for v in proof)
    for item in manifest['cases']:
        ds=read(Path(item['recipe']))
        p=ds['partitions']['test']
        bits=np.random.default_rng(p['bits_seed']).integers(0,2,p['bits_shape'],dtype=np.uint8)
        i,j=p['valid_ui']
        if ds['pattern']!='iid': bits[i:j]=sequence(ds['pattern'],j-i,ds['prbs']['offset_ui'])
        tx=np.array([-3.,-1.,3.,1.])[bits[:,0]*2+bits[:,1]]
        s=ds['sps']
        signal=np.repeat(tx,s)
        u=np.arange(128*s)*np.sqrt(2)*np.pi*ds['fc_ghz']*1e9/ds['fs_hz']
        step=1-np.exp(-u)*(np.sin(u)+np.cos(u))
        h=np.diff(step,prepend=0)
        clean=fftconvolve(signal,h)[:len(signal)]
        noise=np.random.default_rng(p['noise_seed']).standard_normal(len(clean))*np.sqrt(5*10**(-ds['snr_ref_db']/10))
        base=root/'cases'/item['case_id']/('seed_'+str(item['seed']))/'methods'
        for method in item['methods']:
            folder=base/method
            m=read(folder/'metrics.json')
            coeff=np.array([float(row['value']) for row in rows(folder/'taps.csv')])
            pos=np.arange(i,j)*s+m['delay']
            y=np.convolve(clean+noise,coeff)[pos]*m['scale']+m['bias']
            detected=np.array([[0,0],[0,1],[1,1],[1,0]])[np.digitize(y,[-2.,0.,2.])]
            errors=detected!=bits[i:j]
            assert errors.sum()==m['bit_errors'] and errors.any(axis=1).sum()==m['symbol_errors']
            max_mse=max(max_mse,abs(np.mean((tx[i:j]-y)**2)-m['test_mse']))
            def response(name):
                data=np.loadtxt(folder/(name+'.csv'),skiprows=1,delimiter=',')
                assert data.shape==(1201,5) and np.allclose(data[:,0],np.geomspace(1e5,1e11,1201))
                assert np.isfinite(data).all()
                z=data[:,1]+1j*data[:,2]
                assert np.allclose(data[:,3],20*np.log10(abs(z)),atol=1e-10)
                assert np.allclose(data[:,4],np.angle(z,deg=True),atol=1e-10)
                return z
            chan,eq,total,analog=[response(name) for name in ['Channel','Equalizer','Overall','Analog']]
            z=np.exp(-2j*np.pi*np.geomspace(1e5,1e11,1201)/ds['fs_hz'])
            max_eq=max(max_eq,np.max(abs(np.polynomial.polynomial.polyval(z,coeff)-eq)))
            max_chain=max(max_chain,np.max(abs(chan*eq-total)))
            counts+=1
            if manifest['mode']=='eval':
                print(rid,ds['pattern'],ds['fc_ghz'],m['bit_errors'],m['peak_sample'],m['delay'],m['isi'],m['main_tap'])
    print('audited',rid,counts,flush=True)
print(max_mse,max_eq,max_chain)
assert max_mse<1e-10 and max_eq<1e-10 and max_chain<1e-10
```

本次统计 149 条实际运行的计分记录，含 reference 的 48 条、扫描新增 96 条和 5 条指定复评。复用点不重计。错位和错符号数全部吻合，测试 MSE 最大绝对差 1.155×10⁻¹⁴，FIR 复频响最大绝对差 2.809×10⁻¹⁴，级联乘积最大绝对差为 0。
