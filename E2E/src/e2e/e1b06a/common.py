from ..e1b05.common import *
from ..e1b05.receiver import choose,windows
from ..e1b04c.evaluation import waveform
from ..e1b04b.paths import spectrum_stats
from ..physical.base import periodic,state,channel
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
import math
SRC=Path(__file__).parent
DOC=ROOT/'docs/e1b06a'
CFG=ROOT/'configs/e1b06a/formal.json'
N=read(CFG)
HR=ROOT/'runs/e1b05'/N['arms']['05'][0]
HV=ROOT/'review/e1b05'/HR.name
ARMS={'04C':CV,'05':HV}
SEEDS=sum(COHORTS.values(),[])
LABEL={seed:key for key,values in COHORTS.items() for seed in values}
SNR=N['snr']
RXS=N['receivers']
STAGES=['manifest','baseline','analytic','mc','analysis','validation']
IX=['design','slot','iteration']
IP=IX+['path']
KEY=IP+['rx','snr']
def df(p,**kw):return csv(p,low_memory=False,dtype={'design':str,'snr':str},**kw)
def get(d,k):return df(d/(k+'.csv'))
def dump(d,k,rows):save(rows,d/(k+'.csv'))
def txt(d,k,text):(d/k).write_text(text,'utf8',newline='\n')
def both():return pd.concat([get(v,'optimization_trajectory').assign(design=arm) for arm,v in ARMS.items()],ignore_index=True)
def signal_data():return {s:a.sequence(s,int(s!=CAL)) for s in [CAL,*SEEDS]}
def meta(row,path):return {**{k:row[k] for k in IX+['candidate_uid','parameter_hash','sample_id']},'path':path}
def freqs():
    return {k:g.H_real.to_numpy()+1j*g.H_imag.to_numpy() for k,g in get(HV,'spectre_frequency').groupby(['design','candidate_uid'])}
def source_waves(row,path,inputs,refs):
    x=sample(row)
    if path=='P1':return waveform(inputs,x=x),a.pair(x)
    h=refs[row['design'],row['candidate_uid']] if path=='P3' else a.ac(a.pair(x),FREQ)
    return waveform(inputs,h=h),h
def repeats(slot,it,path):
    if path!='P3':return N['base_reps']
    return N['focus_reps'] if it==50 or slot==5 or slot>=3 and it>=15 else N['p3_reps']
def check_inputs(r):
    for k,h in read(r/'manifest/inputs.json').items():check(ROOT.parent/k,h)

