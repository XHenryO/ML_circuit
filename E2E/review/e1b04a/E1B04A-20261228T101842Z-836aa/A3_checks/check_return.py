"""Read-only independent check of E1-B-04A. No circuit tools, no fitted-model code.
Use Python 3.11+, pandas, NumPy, SciPy. Default invocation only prints verification results.
--export creates new CSVs once, alongside this script. Needs local raw OCEAN TSVs.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import argparse
import json
import re

import numpy as np
import pandas as pd
from scipy.interpolate import make_interp_spline


HERE = Path(__file__).resolve().parent
V = HERE.parent
A3 = V / 'A3'
SHARED = V.parents[3] / 'Inverse-main/dataset/setup/inverse/e1b04a' / V.name / 'CTLE-IND'
CAL, GRAD, TEST = 40401, 40402, (40411, 40412, 40413)
GRAY = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
TOL = 2e-11


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tab(folder, name):
    return pd.read_csv(folder / (name + '.csv'), float_precision='round_trip')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def streams(expected):
    out = {}
    for seed in (CAL, GRAD, *TEST):
        split = int(seed != CAL)
        n = (5120, 18432)[split]
        rng = np.random.default_rng([seed, split + 1, 501])
        bits = rng.integers(0, 2, (n, 2), dtype=np.uint8)
        symbols = np.array([-3., -1., 3., 1.])[2 * bits[:, 0] + bits[:, 1]]
        assert sha256(symbols.astype('<f8').tobytes()).hexdigest() == expected[str(seed)]
        out[seed] = (symbols, bits)
    return out


def projected(hz, h, n, phases):
    """Fold positive Fourier harmonics to UI rate, then add conjugates in the time domain."""
    k = np.arange(int(n * 100 / 56) + 1)
    f = (k / n) * 56e9
    z = 1j * f / 20e9
    ch = 1 / (1 + np.sqrt(2.) * z + z ** 2)
    hold = np.sinc(k / n) * np.exp(-1j * np.pi * k / n)
    taper = np.cos(.5 * np.pi * np.clip((f - 80e9) / 20e9, 0, 1)) ** 2
    response = make_interp_spline(hz, h, k=3)(np.maximum(f, hz[0]))
    response[0] = h[0].real / 2  # DC occurs only once.
    spectrum = response * ch * hold * taper
    out = {}
    for phase in phases:
        terms = spectrum * np.exp(2j * np.pi * k / n * phase / 8)
        folded = terms[:n].copy()
        folded[:len(terms) - n] += terms[n:]
        out[phase] = folded
    return out


def at_delays(filters, x, count, delays):
    X = np.fft.fft(x)
    y = {p: 2 * np.fft.ifft(X * filt).real for p, filt in filters.items()}
    return {d: y[d % 8][80 + d // 8:80 + d // 8 + count] for d in delays}


def check_receiver(hz, h, data, q, reference, setting):
    # Calibration data only. Solve each gain and offset independently at all 73 allowed times.
    fixed = tuple(q['fixed'])
    df = int(fixed[0])
    xc = data[CAL][0]
    targets = xc[80:4176]
    y = at_delays(projected(hz, h, len(xc), range(8)), xc, len(targets), range(73))
    fits, costs = {}, {}
    for d, u in y.items():
        design = np.column_stack([u, np.ones_like(u)])
        ab = np.linalg.lstsq(design, targets, rcond=None)[0]
        fits[d] = (d, *ab)
        costs[d] = np.mean((design @ ab - targets) ** 2)
    dr = min(costs, key=costs.get)
    cid = q['candidate_uid']
    for mode, fit in [('F', fixed), ('R', fits[dr])]:
        row = setting.loc[(cid, mode)]
        assert row.d == fit[0]
        np.testing.assert_allclose([row.gain, row.bias], fit[1:], rtol=0, atol=TOL)
    filters = projected(hz, h, 18432, {df % 8, dr % 8})
    tests = []
    for seed in (GRAD, *TEST):
        x, bits = data[seed]
        u = at_delays(filters, x, 16384, {df, dr})
        def calculate(fit):
            d, a, b = fit
            v = a * u[d] + b
            mse = np.mean((v - x[80:16464]) ** 2)
            labels = np.searchsorted([-2., 0., 2.], v, side='right')
            errors = np.count_nonzero(GRAY[labels] != bits[80:16464])
            return mse, errors
        if seed == GRAD:
            gradient_loss = calculate(fixed)[0]
            continue
        # Diagnostic only. Use the frozen phase and refit only gain and bias on CAL.
        affine_only = calculate(fits[df])[0]
        for mode, fit in [('F', fixed), ('R', fits[dr])]:
            v, errors = calculate(fit)
            ref = reference.loc[(cid, mode, seed)]
            assert abs(v - ref.ac_mse) < TOL and errors == ref.ac_bit_errors
            tests.append(dict(candidate_uid=cid, version=q['version'], mode=mode, seed=seed,
                              mse=v, abs_diff=abs(v-ref.ac_mse), bit_errors=errors,
                              phase_time_ui=fit[0]/8, affine_only_mse=affine_only))
    return tests, gradient_loss


def main(export):
    if not __debug__:
        raise RuntimeError('Run without -O')
    assert V.name == 'E1B04A-20261228T101842Z-836aa'
    doc = load(V / 'candidate_manifest.json')
    assert digest(V / 'candidate_manifest.json') == '96308d7eeef7ab6fd5ecc300507598420a96b348bc59de06f56adb2ec55c5d9a'
    assert load(A3 / 'spectre_summary.json') == load(SHARED / 'summary.json') == load(SHARED / 'data/summary.json')
    data = streams(doc['streams'])
    ref = tab(A3, 'communication_metrics').set_index(['candidate_uid', 'mode', 'seed'], verify_integrity=True)
    settings = tab(A3, 'spectre_receivers').set_index(['candidate_uid', 'mode'], verify_integrity=True)
    decks = tab(V, 'deck_audit').set_index('simulation_uid')
    op = tab(A3, 'spectre_op_data').set_index('sample_id')
    dev = tab(A3, 'spectre_mos_op').set_index(['sample_id', 'device_name'])
    hz = np.load(A3 / 'frequency.npy', allow_pickle=False)
    with np.load(A3 / 'spectre_ac_response.npz', allow_pickle=False) as z:
        values = dict(zip(z['sample_ids'], z['H_real'] + 1j * z['H_imag']))
    assert len(values) == 24 and len(ref) == 144
    logs, tests, gl = [], [], {}
    for q in doc['candidates']:
        sid, cid = q['simulation_uid'], q['candidate_uid']
        p = SHARED / '_work_tmp/fixed' / sid
        assert digest(p / 'input.scs') == decks.loc[sid, 'deck_sha256']
        for name, expected in load(p / 'psf_sha256.json').items():
            assert digest(p / 'psf' / name) == expected
        for name, expected in load(p / 'ocean_done.json')['files'].items():
            assert digest(p / name) == expected
        log = (p / 'spectre.log').read_text(encoding='utf8', errors='replace')
        counts = Counter(re.findall(r'WARNING \(([^)]+)\)', log))
        assert 'spectre completes with 0 errors' in log and sum(counts.values()) == 8
        assert counts == {'SFE-1131':4, 'SPECTRE-8059':2, 'SPECTRE-8282':2}
        assert log.count("Scope option " + chr(96) + 'scalefactor') == 4
        assert 'I8:p' in log and 'I9:p' in log
        entries = dict(line.split() for line in (p/'dc.tsv').read_text().splitlines() if line.strip())
        for mos in ['M2', 'M3']:
            assert entries.pop(mos+'.path') == mos
        dc = {k: float(v) for k,v in entries.items()}
        bias = q['parameters_si']['ibias_a']
        power = -dc['vdd_v'] * dc['i_vdd_a']
        assert abs(power-op.loc[sid, 'p_vdd_w']) < 1e-14 and power > 0
        bias_error = max(abs(dc[k] / bias - 1) for k in ['i_bias1_a', 'i_bias2_a'])
        assert bias_error < 1e-6
        margins = []
        for mos in ['M2', 'M3']:
            device = dev.loc[(sid,mos)]
            assert dc[mos+'.region'] == device.region_raw
            margin = dc[mos+'.vds'] - dc[mos+'.vdsat']
            assert abs(margin-device.saturation_margin_v) < 1e-13 and margin > 0
            margins.append(margin)
        a = np.loadtxt(p/'ac.tsv').reshape(1201,4,3)
        np.testing.assert_allclose(a[:,:,0], np.repeat(hz[:,None], 4, axis=1), rtol=1e-8, atol=0)
        vinp,vinn,voutp,voutn = (a[:,:,1] + 1j*a[:,:,2]).T
        np.testing.assert_allclose(vinp-vinn, 1., atol=1e-12, rtol=0)
        h = (voutp-voutn) / (vinp-vinn)
        diff = np.max(abs(h-values[sid]))
        assert diff < 1e-12 and h[0].real < 0
        logs.append(dict(candidate_uid=cid, simulation_uid=sid, power_mW=1000*power, bias_rel_error=bias_error,
                         min_margin_V=min(margins), max_abs_H_error=diff, **counts,
                         spectre_log_sha256=digest(p/'spectre.log'), ac_sha256=digest(p/'ac.tsv'), dc_sha256=digest(p/'dc.tsv')))
        res,gl[cid] = check_receiver(hz, h, data, q, ref, settings)
        tests.extend(res)

    print('Raw checks', len(logs), 'circuits;',len(tests),'receiver/seed records')
    logtab = pd.DataFrame(logs)
    t = pd.DataFrame(tests)
    print('Max AC, MSE and bias differences',logtab.max_abs_H_error.max(), t.abs_diff.max(), logtab.bias_rel_error.max())
    print('Minimum Vds-Vdsat',logtab.min_margin_V.min())
    checks = tab(A3,'central_derivatives')
    for q in doc['candidates'][::4]:
        row = checks[(checks.anchor_uid == q['anchor_uid']) & (checks['mode']=='F')].iloc[0]
        if not row.strict:
            continue
        neg, pos = (q['candidate_uid'].replace('BASE', v) for v in ('NEG','POS'))
        step = tab(V, 'perturbation_details').query('candidate_uid == @pos').realized_step.iloc[0]
        estimate = (gl[pos] - gl[neg]) / (2*step)
        assert abs(estimate-row.observed_gradient_stream) < TOL
        print('Derivative',q['base_sample'],estimate,'AD relative excess',row.ad_dot_unit_F/estimate-1)
    modes = t.groupby(['candidate_uid','mode']).mse.mean().unstack()
    modes['affine_only'] = t.groupby('candidate_uid').affine_only_mse.mean()
    modes['F_time_UI'] = settings.xs('F',level='mode').time_ui
    modes['R_time_UI'] = settings.xs('R',level='mode').time_ui
    modes['model_R_time_UI'] = tab(V,'receiver_settings').query("mode=='R'").set_index('candidate_uid').time_ui
    print(modes.round(7).to_string())
    if export:
        for name,df in [('raw_checks',logtab),('mse_recheck',t),('receiver_diagnostics',modes.reset_index())]:
            df.to_csv(HERE/(name+'.csv'),index=False,float_format='%.17g',mode='x',lineterminator='\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export', action='store_true')
    main(parser.parse_args().export)

