"""Native-grid distance search, fixed-query controls and discrete inverse analysis."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_stage4c import TOPS, stat

MAG = [.25,.5,1.,2.]
PHASE = [2.,5.,10.,20.,30.]
COMPLEX = [.01,.025,.05,.1,.2,.5]
PHYSICAL = {'B01_full_db':MAG,'B02_mlp200_db':MAG,'B03_lf_shape_db':MAG,
            'B06_complex':COMPLEX,'B07_core_db':MAG,'B08_low_db':MAG}
CIRCLE = {'B04_raw_phase_deg':PHASE,'B05_relative_phase_deg':PHASE}
LIMITS = {**PHYSICAL,**CIRCLE}
FULL, MLP, SHAPE, RAW, REL, CX, CORE, LOW = (
    'B01_full_db','B02_mlp200_db','B03_lf_shape_db','B04_raw_phase_deg',
    'B05_relative_phase_deg','B06_complex','B07_core_db','B08_low_db')


def csv(root,name,rows):
    p = root/'tables'/name
    pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')


def feature_arrays(H,f,response_matrix,cfg):
    amp = 20*np.log10(abs(H))
    angle = np.angle(H)
    small,meta = response_matrix({'frequency':f,'magnitude_db':amp},cfg)
    # Circular distance needs only wrapped samples. Unwrapping differs by
    # integer multiples of 2pi and therefore gives the same circular distance.
    delta = angle-angle[:,:1]
    rel = (delta+np.pi)%(2*np.pi)-np.pi
    features = {FULL:amp,MLP:small,SHAPE:amp-amp[:,:1],
                CX:np.column_stack([H.real,H.imag])*np.sqrt(2),
                CORE:amp[:,(f>=10e9)&(f<=40e9)],LOW:amp[:,(f>=1e5)&(f<=1e8)]}
    return features,{RAW:angle,REL:rel},meta


def masks(d):
    return dict(all=np.ones(len(d),bool),OP=d.op.to_numpy(),core_OP=(d.op&d.core_3_10).to_numpy(),
                main_OP=(d.op&d.main_ge3).to_numpy(),high_OP=(d.op&d.high_40_60_ge3).to_numpy())


def datasets(d):
    return {'AB':d.stage.ne('4C').to_numpy(),'C':d.stage.eq('4C').to_numpy(),
            'ABC':np.ones(len(d),bool),'B':d.stage.eq('4B').to_numpy()}


class MetricEngine:
    def __init__(self, request, chunk):
        self.chunk = chunk
        self.device = torch.device('cuda' if request!='cpu' and torch.cuda.is_available() else 'cpu')
        if self.device.type=='cuda':
            try:
                a = torch.rand((4,4),dtype=torch.float64,device=self.device)
                (a@a).sum().item()
            except RuntimeError:
                self.device = torch.device('cpu')

    def tensor(self, x):
        return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float64,device=self.device)

    def prepared(self,x):
        t = self.tensor(x)
        return t,(t*t).sum(1)

    @staticmethod
    def block(x,y,q,r):
        a,an = x
        b,bn = y
        return ((an[q,None]+bn[None,r]-2*(a[q]@b[r].T))/a.shape[1]).clamp_(min=0)

    def matrix(self,x,q,r,exclude=None):
        # One finite query/reference matrix only; full 38k matrices are never formed.
        dev = self.prepared(x)
        qr,rr = self.tensor(q).long(),self.tensor(r).long()
        z = np.empty((len(q),len(r)),dtype=np.float64)
        for lo in range(0,len(q),self.chunk):
            hi = min(len(q),lo+self.chunk)
            z[lo:hi] = self.block(dev,dev,qr[lo:hi],rr).sqrt_().cpu().numpy()
        if exclude is not None:
            z[exclude[q,None]==exclude[None,r]] = np.inf
        return z

    def phase(self,theta,q,r,subsets,exclude,match_mag=None):
        # Chord RMS lower bound refined using Jensen:
        # RMS(angle) >= 2*asin(RMS(chord)/2).
        # Compute every plausible minimum or qualifying joint pair exactly.
        x = self.prepared(np.column_stack((np.cos(theta),np.sin(theta))))
        t = self.tensor(theta)
        qr,rr = self.tensor(q).long(),self.tensor(r).long()
        result = np.full((len(q),len(r)),np.inf)
        for lo in range(0,len(q),self.chunk):
            hi = min(len(q),lo+self.chunk)
            sq = self.block(x,x,qr[lo:hi],rr)
            lower = (2*torch.asin((sq*.5).sqrt().clamp_(max=1))).cpu().numpy()
            different = exclude[q[lo:hi],None]!=exclude[None,r]
            lower[~different] = np.inf
            valid = np.zeros(lower.shape,bool)
            for ri in subsets:
                if not len(ri):
                    continue
                jj = ri[np.argmin(lower[:,ri],axis=1)]
                z = abs(theta[q[lo:hi]]-theta[r[jj]])
                z = np.minimum(z,2*np.pi-z)
                upper = np.sqrt(np.mean(z*z,axis=1))
                valid[:,ri] |= lower[:,ri] <= upper[:,None]+2e-7
            if match_mag is not None:
                valid |= (match_mag[lo:hi]<=2.) & (lower<=np.deg2rad(30)+2e-7)
            valid &= different
            ii,jj = np.where(valid)
            for off in range(0,len(ii),4096):
                a,b = ii[off:off+4096],jj[off:off+4096]
                dist = (t[qr[a+lo]]-t[rr[b]]).abs_()
                dist = torch.minimum(dist,2*np.pi-dist)
                result[a+lo,b] = torch.rad2deg((dist*dist).mean(1).sqrt_()).cpu().numpy()
        return result


def record_dist(z,thresholds,base,rows):
    finite = z[np.isfinite(z)]
    summary = stat(finite)
    for th in thresholds:
        matched = int((z<=th).sum())
        rows.append(dict(**base,threshold=th,query_n=len(z),matched_n=matched,
                         match_rate=matched/len(z) if len(z) else np.nan,
                         finite_n=len(finite),nn_p05=summary['p05'],nn_median=summary['median'],
                         nn_p95=summary['p95']))


def nearest_for_matrix(matrix,idx):
    if not len(idx):
        return np.full(len(matrix),np.inf),np.full(len(matrix),-1,dtype=int)
    subset = matrix[:,idx]
    j = np.argmin(subset,axis=1)
    return subset[np.arange(len(matrix)),j],idx[j]


def complete_matching(root,d,features,engine):
    """Full 38k library. No sampled queries for Euclidean representations."""
    op = d.op.to_numpy()
    top = d.topology.to_numpy()
    design = d.design_id.to_numpy()
    design_dev = engine.tensor(design).long()
    stages = datasets(d)
    sub = masks(d)
    coverage_rows, distances, nearest = [],[],[]
    n = len(d)
    for rep,x in features.items():
        print('Full Euclidean scan',rep,flush=True)
        f = engine.prepared(x)
        for t in TOPS:
            r = np.flatnonzero(top==t)
            rr = engine.tensor(r).long()
            cuts = {(stage,s):np.flatnonzero(stage_mask[r] & (op[r] if s=='OP' else True))
                    for stage,stage_mask in stages.items() if stage!='B' for s in ('all','OP')}
            estimates = {k:np.full(n,np.inf) for k in cuts}
            ids = {k:np.full(n,-1) for k in cuts}
            dev_cuts = {k:engine.tensor(v).long() for k,v in cuts.items()}
            for i in range(0,n,engine.chunk):
                j = min(n,i+engine.chunk)
                q = torch.arange(i,j,device=engine.device)
                mat = engine.block(f,f,q,rr)
                mat.masked_fill_(design_dev[q,None]==design_dev[None,rr],torch.inf)
                for k,ic in dev_cuts.items():
                    if not len(ic):
                        continue
                    val,rel = mat[:,ic].min(1)
                    idx = r[cuts[k][rel.cpu().numpy()]]
                    good = np.isfinite(val.cpu().numpy())
                    estimates[k][i:j] = np.where(good,
                        np.sqrt(np.mean((x[i:j]-x[idx])**2,axis=1)),np.inf)
                    ids[k][i:j] = np.where(good,idx,-1)
            for (stage,s),vals in estimates.items():
                keep = stages[stage] & (op if s=='OP' else True)
                for src in TOPS:
                    for subset in (('all',) if s=='all' else ('OP','core_OP','main_OP','high_OP')):
                        sel = keep & sub[subset] & (top==src)
                        record_dist(vals[sel],PHYSICAL[rep],dict(scope='full_library',dataset=stage,
                            representation=rep,subset=subset,source=src,target=t,ref_n=len(cuts[(stage,s)])),coverage_rows)
                if stage=='ABC':
                    dist = vals[keep]
                    # Histograms contain the actual nearest distances and support ECDF rendering.
                    for src in TOPS:
                        z = vals[keep&(top==src)]
                        for th in np.r_[0,np.geomspace(.01,20,90)]:
                            distances.append(dict(representation=rep,subset=s,source=src,target=t,
                                threshold=th,cdf=float((z<=th).mean()) if len(z) else np.nan))
                    if rep in (FULL,CORE) and s=='OP':
                        valid = np.flatnonzero(keep & np.isfinite(vals))
                        nearest.append(pd.DataFrame(dict(representation=rep,source_uid=d.uid.iloc[valid].to_numpy(),
                            target=t,nearest_uid=d.uid.iloc[ids[(stage,s)][valid]].to_numpy(),rms_db=vals[valid])))
    csv(root,'cross_topology_full.csv',coverage_rows)
    csv(root,'nearest_distance_ecdf.csv',distances)
    pd.concat(nearest,ignore_index=True).to_csv(root/'tables/nearest_full_selected.csv.gz',
        index=False,encoding='utf-8',compression='gzip')


class FixedStudy:
    def __init__(self,root,d,features,phase,H,f,params,q,label,high,error,engine,rng,reps):
        self.root,self.d,self.feat,self.theta = root,d,features,phase
        self.H,self.f,self.params,self.q,self.label = H,f,params,q,label
        self.high,self.error,self.engine,self.rng,self.reps = high,error,engine,rng,reps
        self.top,self.op = d.topology.to_numpy(),d.op.to_numpy()
        self.design = d.design_id.to_numpy()
        self.subs,self.stage = masks(d),datasets(d)
        self.rec,self.repeats,self.error_rows,self.match_stats = [],[],[],[]
        self.near,self.solutions,self.sensitivity,self.front,self.separability = [],[],[],[],[]
        self.pair_trade,self.votes,self.special = [],[],[]
        self.fixed_dist,self.fixed_ids,self.equal_by_top = {},{},{}
        self.power_winners = defaultdict(dict)
        self.own_equal = np.zeros(len(q))
        self.blocked = np.zeros(len(d),bool)
        self.blocked[q] = True
        self.equal_limit = {}
        self.physical = {}
        self.variants = {}
        self.audit = []
        for s in ('all','OP'):
            allowed = (self.op if s=='OP' else np.ones(len(d),bool)) & ~self.blocked
            self.equal_limit[s] = (min(int((allowed & self.stage['AB'] & (self.top==t)).sum()) for t in TOPS),
                min(int((allowed & self.stage[k] & (self.top==t)).sum()) for k in ('B','C') for t in TOPS))

    def reference(self,t):
        return np.flatnonzero((self.top==t)&~self.blocked)

    def selections(self,r):
        return {(ds,s):np.flatnonzero(self.stage[ds][r] & (self.op[r] if s=='OP' else True))
                for ds in ('AB','C','ABC','B') for s in ('all','OP')}

    def describe(self,t,r,mats,cuts):
        q = self.q
        for rep,m in mats.items():
            for (ds,s),ref in cuts.items():
                if ds=='B':
                    continue
                dist,j = nearest_for_matrix(m,ref)
                key = rep,ds,s,t
                self.fixed_dist[key] = dist
                self.fixed_ids[key] = np.where(j>=0,r[np.maximum(0,j)],-1)
                for fold in np.unique(self.label):
                    for src in TOPS:
                        for sub in (('all',) if s=='all' else ('OP','core_OP','main_OP','high_OP')):
                            take = (self.label==fold)&(self.top[q]==src)&self.subs[sub][q]
                            record_dist(dist[take],LIMITS[rep],dict(scope='fixed',query_source=fold,
                                dataset=ds,representation=rep,subset=sub,source=src,target=t,ref_n=len(ref)),self.match_stats)
                if ds!='ABC' or s!='OP':
                    continue
                good = np.isfinite(dist)
                self.near.extend(dict(query_uid=self.d.uid.iloc[a],target=t,representation=rep,
                     nearest_uid=self.d.uid.iloc[b],distance=v)
                     for a,b,v in zip(q[good],r[j[good]],dist[good]))
                if rep in (FULL,CORE,LOW,MLP):
                    difference = abs(self.feat[FULL][q[good]]-self.feat[FULL][r[j[good]]])
                    dc = abs(self.feat[CORE][q[good]]-self.feat[CORE][r[j[good]]])
                    keys = [f'gain_{g}ghz_db' for g in (10,25,40,50)]
                    gains = self.d[keys].to_numpy(float)
                    key_errors = abs(gains[q[good]]-gains[r[j[good]]])
                    for k,(a,b,v,e,core) in enumerate(zip(q[good],r[j[good]],dist[good],difference,dc)):
                        self.rec.append(dict(query_uid=self.d.uid.iloc[a],target=t,selection=rep,
                            nearest_uid=self.d.uid.iloc[b],rms=v,full_max_abs_db=e.max(),
                            full_p95_abs_db=np.percentile(e,95),core_rms_db=np.sqrt(np.mean(core*core)),
                            **{f'abs_{g}ghz_db':v0 for g,v0 in zip((10,25,40,50),key_errors[k])}))

    def fair(self,t,r,mats,cuts):
        q = self.q
        rep_keys = (FULL,MLP,CORE,LOW)
        balanced = {}
        for s,(nab,nbc) in self.equal_limit.items():
            balanced[s] = np.full((self.reps,len(q)),np.nan)
            keep = self.op[q] if s=='OP' else np.ones(len(q),bool)
            eligible = {'AB_full':cuts['AB',s],'ABC_full':cuts['ABC',s]}
            for rep in rep_keys:
                m = mats[rep]
                for name,ref in eligible.items():
                    z,_ = nearest_for_matrix(m,ref)
                    self.fair_rows(rep,s,t,name,-1,len(ref),z,keep)
            for it in range(self.reps):
                sets = {'AB_equal':('AB',nab),'ABC_equal':('ABC',nab),'B_equal':('B',nbc),'C_equal':('C',nbc)}
                draws = {k:self.rng.choice(cuts[ds,s],n,False) for k,(ds,n) in sets.items()}
                if it==0:
                    self.equal_by_top[t,s] = r[draws['ABC_equal']]
                for rep in rep_keys:
                    for name,ref in draws.items():
                        z,_ = nearest_for_matrix(mats[rep],ref)
                        self.fair_rows(rep,s,t,name,it,len(ref),z,keep)
                        if rep==FULL and name=='ABC_equal' and s=='OP':
                            balanced[s][it] = z
        self.own_equal[self.top[q]==t] = (balanced['OP'][:,self.top[q]==t]<=1.).mean(0)

    def fair_rows(self,rep,s,t,name,it,n,z,keep):
        q = self.q
        for fold in np.unique(self.label):
            for src in TOPS:
                for region in (('all',) if s=='all' else ('OP','core_OP','main_OP','high_OP')):
                    take = (self.label==fold)&(self.top[q]==src)&self.subs[region][q]&keep
                    if take.any():
                        record_dist(z[take],MAG,dict(query_source=fold,representation=rep,subset=s,
                            source=src,target=t,region=region,comparison=name,repeat=it,ref_n=n),self.repeats)
        for src in TOPS:
            window = (self.label=='historical_validation')&(self.top[q]==src)&keep
            for label,region in [('top_decile',self.high[q]),('other',~self.high[q])]:
                take = window&region
                if take.any():
                    vals = z[take]
                    ss = stat(vals[np.isfinite(vals)])
                    self.error_rows.append(dict(source=src,target=t,subset=s,stratum=label,comparison=name,
                        repeat=it,representation=rep,ref_n=n,query_n=len(vals),median=ss['median'],
                        matched_1db=int((vals<=1.).sum()),rate=float((vals<=1.).mean())))

    def inverse(self,t,r,m):
        q = self.q
        r_op = self.op[r]
        p = self.d.power_mw.iloc[r].to_numpy(float)
        gain = self.d.peak_gain_db.iloc[r].to_numpy(float)
        low = self.d.lf_gain_db.iloc[r].to_numpy(float)
        core_gain = self.feat[CORE][r].mean(1)
        fields,x = self.params[t]
        local = r - np.flatnonzero(self.top==t)[0]
        rx = x[local]
        limits = [('full',FULL,1.),('core',CORE,1.),('complex',CX,.05)]
        for row,a in enumerate(q):
            base = dict(query_uid=self.d.uid.iloc[a],source=self.top[a],query_source=self.label[row],
                        target=t,query_OP=bool(self.op[a]),query_core=bool(self.subs['core_OP'][a]),
                        query_main=bool(self.subs['main_OP'][a]),query_high=bool(self.subs['high_OP'][a]))
            full = r_op&(m[FULL][row]<=1)
            conditions = {name:r_op&(m[rep][row]<=th) for name,rep,th in limits}
            conditions.update(full_core=full&(m[CORE][row]<=1),
              full_gain_minus5=full&(gain>=-5),full_raw_phase_10=full&(m[RAW][row]<=10),
              full_rel_phase_10=full&(m[REL][row]<=10))
            for name,selector in conditions.items():
                self.pick(base,row,t,name,selector,r,p,gain,low,core_gain,m[FULL][row])
            for g in (-np.inf,-10.,-5.,0.):
                for pw in (.5,1.,2.,np.inf):
                    selector = full&(gain>=g)&(p<=pw)
                    self.pick(base,row,t,f'gain{g:g}_power{pw:g}',selector,r,p,gain,low,core_gain,m[FULL][row])
            ix = np.flatnonzero(full)
            if not len(ix):
                self.solutions.append(dict(**base,n_candidates=0))
                continue
            ranked = ix[np.argsort(m[FULL][row,ix],kind='stable')]
            ref = ranked[0]
            xx = rx[ix]
            n_designs = len(set(self.design[r[ix]]))
            diag = dict(**base,n_candidates=n_designs,observations=len(ix),nearest_uid=self.d.uid.iloc[r[ref]],
                parameter_rms_to_nearest_max=float(np.sqrt(np.mean((xx-rx[ref])**2,axis=1)).max()),
                parameter_rms_coordinate_span=float(np.sqrt(np.mean(np.ptp(xx,axis=0)**2))),
                power_min_mw=float(p[ix].min()),power_max_mw=float(p[ix].max()),
                peak_gain_min_db=float(gain[ix].min()),peak_gain_max_db=float(gain[ix].max()),
                span_json=json.dumps(dict(zip(fields,np.ptp(xx,axis=0).round(8).tolist()))))
            self.solutions.append(diag)
            front = discrete_front(m[FULL][row],p,gain,ix)
            # Keep winning real circuits; every row is one actually simulated design.
            for i in front:
                self.front.append(dict(**base,candidate_uid=self.d.uid.iloc[r[i]],
                    error_db=m[FULL][row,i],power_mw=p[i],peak_gain_db=gain[i],lf_gain_db=low[i]))

    def pick(self,base,row,t,name,sel,r,p,gain,low,core_gain,mag):
        ix = np.flatnonzero(sel & np.isfinite(p) & np.isfinite(gain))
        if len(ix):
            j = ix[np.lexsort((r[ix],mag[ix],p[ix]))[0]]
            best = dict(uid=self.d.uid.iloc[r[j]],power_mw=p[j],peak_gain_db=gain[j],
                        lf_gain_db=low[j],core_gain_db=core_gain[j],full_rms_db=mag[j])
            self.power_winners[row,name][t] = best
        else:
            best = {}
        self.sensitivity.append(dict(**base,constraint=name,candidate_n=len(ix),**best))

    def feasibility(self):
        q = self.q
        records,details = [],[]
        for rep,limits in LIMITS.items():
            for ds in ('AB','ABC'):
                matrix = np.column_stack([self.fixed_dist[rep,ds,'OP',t] for t in TOPS])
                for tol in limits:
                    possible = matrix<=tol
                    k = possible.sum(1)
                    for subset,sg in self.query_groups():
                        m = k[sg]
                        records.append(dict(**subset,dataset=ds,representation=rep,threshold=tol,
                             query_n=len(m),mean_K=m.mean(),**{f'K{n}':int((m==n).sum()) for n in range(5)}))
                    if tol==1 and rep==FULL:
                        for i,a in enumerate(q):
                            details.append(dict(query_uid=self.d.uid.iloc[a],query_source=self.label[i],
                                                topology=self.top[a],dataset=ds,K=int(k[i]),
                                                matches='|'.join(t for t,ok in zip(TOPS,possible[i]) if ok),
                                                op=bool(self.op[a]),core_op=bool(self.subs['core_OP'][a]),
                                                high_op=bool(self.subs['high_OP'][a])))
        csv(self.root,'feasible_topology_count.csv',records)
        csv(self.root,'feasibility_per_query.csv',details)

    def query_groups(self):
        q = self.q
        for fold in ('historical_validation','new_C'):
            for region,select in self.subs.items():
                for src in ('all',*TOPS):
                    sel = (self.label==fold)&select[q] & (True if src=='all' else self.top[q]==src)
                    if sel.any():
                        yield dict(query_source=fold,region=region,source=src),sel

    def winners(self):
        q = self.q
        names = sorted({x[1] for x in self.power_winners})
        out, sens, pair = [],[],[]
        for group,mask in self.query_groups():
            rr = np.flatnonzero(mask)
            for name in names:
                sites = [self.power_winners.get((i,name),{}) for i in rr]
                wins = [min(site,key=lambda t:(site[t]['power_mw'],site[t]['full_rms_db'],t)) if site else 'none' for site in sites]
                for t in ('none',*TOPS):
                    out.append(dict(**group,constraint=name,winner=t,n=len(rr),wins=wins.count(t),
                                    rate=wins.count(t)/len(rr),available=sum(t in s for s in sites)))
                winners = [s[t] for s,t in zip(sites,wins) if t!='none']
                power = [v['power_mw'] for v in winners]
                sens.append(dict(**group,constraint=name,n=len(rr),any_n=len(winners),
                    rate=len(winners)/len(rr),**{f'K{k}':sum(len(s)==k for s in sites) for k in range(5)},
                    min_power_median=np.median(power) if power else np.nan,
                    lf_gain_median=np.median([v['lf_gain_db'] for v in winners]) if winners else np.nan,
                    core_gain_median=np.median([v['core_gain_db'] for v in winners]) if winners else np.nan))
                if name in ('full','full_core','full_raw_phase_10','gain-5_power1'):
                    for row,site in zip(rr,sites):
                        if group['source']!='all' or group['region']!='all':
                            continue
                        if all(t in site for t in ('SD-CTLE','CTLE-RC')):
                            sd,rc = (site[t] for t in ('SD-CTLE','CTLE-RC'))
                            pair.append(dict(**group,query_uid=self.d.uid.iloc[q[row]],query_topology=self.top[q[row]],
                                constraint=name,sd_uid=sd['uid'],rc_uid=rc['uid'],sd_power=sd['power_mw'],
                                rc_power=rc['power_mw'],rc_minus_sd_mw=rc['power_mw']-sd['power_mw'],
                                rc_minus_sd_peak_db=rc['peak_gain_db']-sd['peak_gain_db']))
        wins = pd.DataFrame(out)
        # Macro rate uses each source topology at equal weight; only present strata are averaged.
        groups = ['query_source','region','constraint','winner']
        macro = wins[wins.source.ne('all')].groupby(groups,as_index=False).agg(
            rate=('rate','mean'),balanced_source_n=('source','size')).assign(source='macro_4_topologies')
        csv(self.root,'pareto_topology_comparison.csv',pd.concat([wins,macro],ignore_index=True))
        csv(self.root,'gain_power_sensitivity.csv',sens)
        csv(self.root,'sd_rc_same_goal_power.csv',pair)
        self.pair_trade = pair

    def separation(self):
        reps = {k:self.feat[k] for k in (FULL,MLP,CX,CORE)}
        phase = np.column_stack((np.cos(self.theta[REL]),np.sin(self.theta[REL])))
        phase *= np.sqrt(2)*180/np.pi
        reps['relative_phase_chord_deg'] = phase
        q = self.q
        for w in (.25,1.,4.):
            # Normalize each block to RMS and express it in units of the fixed engineering tolerance.
            a,b = self.feat[MLP],phase
            z = np.column_stack((a/np.sqrt(a.shape[1]),np.sqrt(w)*b/(10*np.sqrt(b.shape[1]))))
            reps[f'mlp_db_plus_relative_phase_w{w:g}'] = z*np.sqrt(z.shape[1])
        for s in ('all','OP'):
            r = np.concatenate([self.equal_by_top[t,s] for t in TOPS])
            k = min(5,len(r))
            for name,features in reps.items():
                m = self.engine.matrix(features,q,r,self.design)
                n = np.argpartition(m,k-1,axis=1)[:,:k]
                pure = (self.top[r[n]]==self.top[q,None]).mean(1)
                same = self.top[r][None,:]==self.top[q,None]
                within = np.where(same,m,np.inf).min(1)
                cross = np.where(~same,m,np.inf).min(1)
                for base,sel in self.query_groups():
                    sel &= (self.op[q] if s=='OP' else True)
                    if not sel.any():
                        continue
                    wa,ca = within[sel],cross[sel]
                    self.separability.append(dict(**base,reference_subset=s,representation=name,n=int(sel.sum()),
                        equal_candidate_per_topology=len(r)//4,k=k,mean_purity=pure[sel].mean(),
                        same_nn_median=np.median(wa[np.isfinite(wa)]) if np.isfinite(wa).any() else np.nan,
                        other_nn_median=np.median(ca[np.isfinite(ca)]) if np.isfinite(ca).any() else np.nan,
                        other_closer_rate=float((ca<wa).mean())))
        csv(self.root,'feature_representation_comparison.csv',self.separability)

    def special_cases(self):
        q = self.q
        m = np.column_stack([self.fixed_dist[FULL,'ABC','OP',t] for t in TOPS])
        shape = np.column_stack([self.fixed_dist[SHAPE,'ABC','OP',t] for t in TOPS])
        raw = np.column_stack([self.fixed_dist[RAW,'ABC','OP',t] for t in TOPS])
        rel = np.column_stack([self.fixed_dist[REL,'ABC','OP',t] for t in TOPS])
        b = self.d.iloc[q]
        evidence, ind_path = [],[]
        for i,t in enumerate(TOPS):
            own = self.top[q]==t
            other = np.arange(len(TOPS))!=i
            cross = m[:,other].min(1)
            only = (m[:,i]<=1)&(cross>1)
            categories = [('nearest_other',self.op[q]&own),('high',self.subs['high_OP'][q]&own),
                          ('core',self.subs['core_OP'][q]&own)]
            inds = self.d.ind_h.notna() if 'ind_h' in self.d else pd.Series(False,index=self.d.index)
            if t=='CTLE-IND':
                small = self.d.loc[inds & self.stage['AB'],'ind_h'].quantile(.2)
                categories.append(('small_ind_H_AB_P20',self.op[q]&own&b.ind_h.le(small).to_numpy()))
            if t=='CTLE-Path':
                categories.append(('high_error_low_band',own&self.high[q]))
            for name,mask in categories:
                for fold in np.unique(self.label):
                    take = mask&(self.label==fold)
                    if not take.any():
                        continue
                    ind_path.append(dict(topology=t,query_source=fold,region=name,query_n=int(take.sum()),
                        own_match_n=int((take&(m[:,i]<=1)).sum()),unique_n=int((take&only).sum()),
                        unique_stable_n=int((take&only&(self.own_equal>=.8)).sum()),
                        other_magnitude_median=float(np.median(cross[take])),
                        other_shape_median=float(np.median(shape[take][:,other].min(1))),
                        other_raw_phase_median=float(np.median(raw[take][:,other].min(1))),
                        other_relative_phase_median=float(np.median(rel[take][:,other].min(1))),
                        lf_polarity_negative_n=int((take&(abs(self.theta[RAW][q,0])>np.pi/2)).sum()),
                        peak_gain_median=float(b.peak_gain_db.iloc[take].median()),
                        power_mw_median=float(b.power_mw.iloc[take].median())))
            preferred = ['high','core','nearest_other'] if t=='CTLE-Path' else ['core','high','nearest_other']
            selected = []
            for label in preferred:
                a = next(v for n,v in categories if n==label)
                good = np.flatnonzero(a&only&(self.own_equal>=.8))
                if len(good):
                    selected.append((f'{label}_robust_library_unique',int(good[np.argmax(cross[good])])))
                    break
            if not selected:
                good = np.flatnonzero(own&self.op[q])
                if len(good):
                    selected.append(('largest_cross_distance',int(good[np.argmax(cross[good])])))
            if t in ('SD-CTLE','CTLE-RC'):
                j = TOPS.index('SD-CTLE' if t=='CTLE-RC' else 'CTLE-RC')
                both = np.flatnonzero(own&self.subs['core_OP'][q]&(m[:,j]<=1))
                if len(both):
                    selected.append(('SD_RC_matched_core',int(both[np.argmin(m[both,j])])))
            for label,irow in selected:
                for dest in ('query',*TOPS):
                    idx = int(q[irow]) if dest=='query' else int(self.fixed_ids[FULL,'ABC','OP',dest][irow])
                    if idx<0:
                        continue
                    qindex = q[irow]
                    u = self.d.iloc[idx]
                    delta = self.feat[FULL][qindex]-self.feat[FULL][idx]
                    dphi = abs(self.theta[RAW][qindex]-self.theta[RAW][idx])
                    dphi = np.minimum(dphi,2*np.pi-dphi)
                    evidence.append(dict(case_id=f'{t}_{label}',kind=label,role=dest,uid=u.uid,topology=u.topology,
                        query_source=self.label[irow],uid_index=idx,query_index=int(qindex),core=bool(self.subs['core_OP'][qindex]),
                        robust_equal_self_rate=self.own_equal[irow],peak_ghz=u.peak_ghz,
                        peaking_db=u.peaking_db,peak_gain_db=u.peak_gain_db,lf_gain_db=u.lf_gain_db,power_mw=u.power_mw,
                        full_rms=float(np.sqrt(np.mean(delta*delta))),
                        shape_rms=float(np.sqrt(np.mean((delta-delta[0])**2))),
                        raw_phase_rms_deg=float(np.rad2deg(np.sqrt(np.mean(dphi*dphi))))))
        csv(self.root,'ind_path_special_analysis.csv',ind_path)
        csv(self.root,'representative_cases.csv',evidence)
        waves = []
        for r in evidence:
            idx = r['uid_index']
            for hz,g,ph in zip(self.f,self.feat[FULL][idx],self.theta[RAW][idx]):
                waves.append(dict(case_id=r['case_id'],role=r['role'],uid=r['uid'],
                    frequency_hz=hz,magnitude_db=g,phase_deg=np.rad2deg(ph)))
        csv(self.root,'representative_bode_values.csv',waves)

    def focus_tables(self):
        query = self.q
        d = self.d.iloc[query]
        out = []
        for i,t in enumerate(('SD-CTLE','CTLE-RC')):
            ref = 'CTLE-RC' if t=='SD-CTLE' else 'SD-CTLE'
            for fold in np.unique(self.label):
                for sub in ('OP','core_OP','high_OP'):
                    select = (self.label==fold)&self.subs[sub][query]&d.topology.eq(t).to_numpy()
                    for rep in (FULL,MLP,SHAPE,RAW,REL,CX,CORE):
                        for ds in ('AB','ABC'):
                            z = self.fixed_dist[rep,ds,'OP',ref][select]
                            record_dist(z,LIMITS[rep],dict(source=t,target=ref,dataset=ds,
                                query_source=fold,subset=sub,representation=rep),out)
        csv(self.root,'sd_rc_overlap.csv',out)
        rows = []
        for t in TOPS:
            block = self.d[self.d.topology.eq(t)]
            for (stage,group), z in block.groupby(['stage','group']):
                u = z[z.op]
                rows.append(dict(topology=t,stage=stage,group=group,n=len(z),op_n=len(u),
                    core_op_n=int(u.core_3_10.sum()),high_op_n=int(u.high_40_60_ge3.sum()),
                    op_peak_db_median=u.peak_gain_db.median(),op_power_mw_median=u.power_mw.median()))
        csv(self.root,'physical_group_focus.csv',rows)

    def verify(self):
        pd.DataFrame(self.audit).to_csv(self.root/'tables/independent_distance_checks.csv',
                                       encoding='utf-8-sig',index=False)
        if any(not r['pass'] for r in self.audit):
            raise ValueError('Independent numerical review failed')

    def run(self):
        q = self.q
        for t in TOPS:
            r = self.reference(t)
            cuts = self.selections(r)
            print('Fixed query scan',t,'references',len(r),flush=True)
            mats = {key:self.engine.matrix(x,q,r,self.design) for key,x in self.feat.items()}
            alt = [v for (ds,_),v in cuts.items() if ds in ('AB','C')]
            for key,x in self.theta.items():
                print(' Circular phase exact refinement',key,t,flush=True)
                mats[key] = self.engine.phase(x,q,r,alt,self.design,mats[FULL])
            self.check_one(t,q,r,mats,cuts['ABC','OP'])
            self.describe(t,r,mats,cuts)
            self.fair(t,r,mats,cuts)
            self.inverse(t,r,mats)
            del mats
        self.verify()
        self.feasibility()
        self.winners()
        self.separation()
        self.special_cases()
        self.focus_tables()
        csv(self.root,'cross_topology_fixed.csv',self.match_stats)
        csv(self.root,'equal_size_repeats.csv',self.repeats)
        eq = pd.DataFrame(self.repeats)
        keys = ['query_source','representation','subset','source','target','region','comparison','threshold','ref_n']
        csv(self.root,'equal_size_comparison.csv',eq.groupby(keys,as_index=False).agg(
            mean=('match_rate','mean'),sd=('match_rate','std'),min=('match_rate','min'),max=('match_rate','max'),
            reps=('match_rate','size'),query_n=('query_n','first'),median_nn=('nn_median','mean')))
        csv(self.root,'historical_high_error_coverage.csv',self.error_rows)
        csv(self.root,'fixed_nearest_uid.csv',self.near)
        csv(self.root,'fixed_nearest_point_differences.csv',self.rec)
        csv(self.root,'inverse_parameter_diversity.csv',self.solutions)
        csv(self.root,'candidate_constraint_winners.csv',self.sensitivity)
        csv(self.root,'pareto_candidates.csv',self.front)
        self.embedding()

    def check_one(self,t,q,r,mats,refs):
        if not len(refs) or not len(q):
            return
        # Independent reference loop checks random fixed query minima,
        # including the chord refinement against exhaustive circular phase.
        for i in self.rng.choice(len(q),min(5,len(q)),False):
            n = q[i]
            valid = refs[self.design[r[refs]]!=self.design[n]]
            if not len(valid):
                continue
            ix = r[valid]
            for key in (FULL,MLP,CX,CORE,RAW,REL):
                if key in self.theta:
                    a = self.theta[key]
                    z = abs(a[n]-a[ix])
                    z = np.rad2deg(np.minimum(z,2*np.pi-z))
                else:
                    a = self.feat[key]
                    z = a[n]-a[ix]
                expected = np.sqrt(np.mean(z*z,axis=1)).min()
                actual = mats[key][i,valid].min()
                self.audit.append(dict(target=t,representation=key,query_uid=self.d.uid.iloc[n],
                    candidates=len(valid),direct_min=expected,block_min=actual,
                    **{'pass':bool(np.isclose(expected,actual,rtol=1e-7,atol=5e-7))}))
            mag = np.sqrt(np.mean((self.feat[FULL][n]-self.feat[FULL][ix])**2,axis=1))
            a = self.theta[RAW]
            phi = abs(a[n]-a[ix])
            phase = np.rad2deg(np.sqrt(np.mean(np.minimum(phi,2*np.pi-phi)**2,axis=1)))
            expected = int(((mag<=1)&(phase<=10)).sum())
            actual = int(((mats[FULL][i,valid]<=1)&(mats[RAW][i,valid]<=10)).sum())
            self.audit.append(dict(target=t,representation='joint_1db_10deg',query_uid=self.d.uid.iloc[n],
                candidates=len(valid),direct_min=expected,block_min=actual,**{'pass':expected==actual}))

    def embedding(self):
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        ix = np.concatenate([self.rng.choice(np.flatnonzero(self.top==t),min(200,(self.top==t).sum()),False)
                             for t in TOPS])
        value = self.feat[MLP][ix]
        pca = PCA(n_components=min(32,len(ix)-1),random_state=42)
        p = pca.fit_transform(value)
        meta = self.d.iloc[ix][['uid','topology','stage','op']].copy()
        meta['pca_x'],meta['pca_y'] = p[:,:2].T
        meta['pca_ratio_1'],meta['pca_ratio_2'] = pca.explained_variance_ratio_[:2]
        try:
            embedded = TSNE(n_components=2,perplexity=min(30,(len(ix)-1)//3),random_state=42,
                            init='pca',learning_rate='auto').fit_transform(p)
            meta['tsne_x'],meta['tsne_y'] = embedded.T
        except (RuntimeError, ValueError) as exc:
            (self.root/'logs/embedding_warning.txt').write_text(repr(exc),encoding='utf8')
        csv(self.root,'embedding_coordinates.csv',meta)


def discrete_front(error,power,gain,subset):
    # Lexicographic ordering makes every possible dominator precede the point.
    arr = subset[np.lexsort((-gain[subset],power[subset],error[subset]))]
    frontier, barrier = [],[]
    for i in arr:
        if any(power[j]<=power[i] and gain[j]>=gain[i] for j in barrier):
            continue
        frontier.append(i)
        barrier = [j for j in barrier if not (power[i]<=power[j] and gain[i]>=gain[j])]
        barrier.append(i)
    return frontier
