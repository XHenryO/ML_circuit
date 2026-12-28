from base01 import *
def compact(R,Q):
    # Archive the generated high precision tables in the run. Keep plain CSV sufficient to recompute in review.
    names=['outlier_analysis','per_sample_metrics','pole_zero_metrics','frequency_error_statistics']
    whole=R/'detailed'
    whole.mkdir(exist_ok=True)
    assert R.parent.resolve()==ROOT/'runs' and Q.parent.resolve()==ROOT/'review' and R.name==Q.name
    for k in names:
        if not (whole/k).exists():
            assert (Q/k).resolve().parent==Q
            (Q/k).rename(whole/k)
    for k in names[1:]:
        for src in (whole/k).glob('*/*.csv'):
            path=Q/src.relative_to(whole)
            path.parent.mkdir(parents=True,exist_ok=True)
            if k=='per_sample_metrics':
                keep='topology uid sample_id split numeric_op_pass difficulty version group seed mag_rmse phase_rmse complex_pct complex_nrmse delay_rmse mag_28 phase_28 delay_28 complex28_pct interp28_pct interp28_mag interp28_phase interp28_delay amplitude_sse phase_sse reference_energy complex_sse stable decay_ui mag_rmse_outlier phase_rmse_outlier complex_pct_outlier delay_rmse_outlier boundary_margin cutoff_error_hz'.split()
                d=pd.read_csv(src,usecols=lambda c:c in keep or (c.startswith(('core_','link_','high_','low_','mid_','mask')) and c.endswith(tuple(MAIN))),float_precision='round_trip')
                table(path,d)
            else:
                df=csv(src)
                df.to_csv(path.with_suffix('.csv.gz'),index=False,float_format='%.12g',compression={'method':'gzip','compresslevel':4,'mtime':0})
    flagged=[]
    for p in (whole/'outlier_analysis').glob('*/*.csv'):
        v=csv(p)
        flagged.append(v[(v.share>.01)|v.extreme|(v.raw_share>.01)])
    table(Q/'outlier_analysis.csv',pd.concat(flagged))
    save(R/'detailed_hashes.json',{p.relative_to(whole).as_posix():sha(p) for p in whole.rglob('*.csv')})
    print('compact complete',flush=True)
