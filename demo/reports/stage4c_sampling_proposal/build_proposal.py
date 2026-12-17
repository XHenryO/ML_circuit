"""Offline Stage 4C proposal builder. No simulator or model imports.

Run from the repository root: python demo/reports/stage4c_sampling_proposal/build_proposal.py
"""
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
JOINT = ROOT / 'Inverse-main/dataset/analysis/stage4ab/joint_analysis'
SOURCE = ROOT / 'demo/reports/step3d_stage4c_preparation/stage4c_group_evidence.csv'
BOUNDS = JOINT / 'stage4b_sampling_bounds.csv'

# Every count includes its 10% frozen blind allocation. Group names are historical.
QUOTAS = {
    'SD-CTLE': {'global_lhs': 2200, 'high_frequency_tradeoff': 1350,
                'high_frequency_extension': 100, 'high_frequency_long_channel': 450,
                'high_peaking': 900},
    'CTLE-IND': {'global_lhs': 1900, 'high_frequency_extension': 400,
                 'high_frequency_tradeoff': 650, 'high_frequency_transition': 900,
                 'high_peaking': 100, 'midband_gain_tradeoff': 1050},
    'CTLE-RC': {'global_lhs': 1800, 'moderate_peaking': 850,
                'high_frequency': 450, 'dual_objective': 650,
                'high_peaking': 350, 'low_rlf': 250,
                'low_clf': 250, 'high_clf': 400},
    'CTLE-Path': {'global_lhs': 2200, 'high_frequency_A': 1050,
                  'moderate_peaking': 1050, 'transition_B': 350,
                  'mid_high_frequency': 350},
}
SEEDS = {'SD-CTLE': 4401, 'CTLE-IND': 4402,
         'CTLE-RC': 4403, 'CTLE-Path': 4404}
GEOMETRY = {'w_finger_m': 1e-8, 'l_m': 1e-9,
            'ws_finger_m': 1e-8, 'ls_m': 1e-9}
UNITS = {'w_finger_m': 'm', 'l_m': 'm', 'ws_finger_m': 'm',
         'ls_m': 'm', 'rl_ohm': 'ohm', 'rs_ohm': 'ohm',
         'rlf_ohm': 'ohm', 'cs_f': 'F', 'clf_f': 'F',
         'cmul_f': 'F', 'ibias_a': 'A', 'ibiass_a': 'A',
         'ind_h': 'H', 'rmul_ohm': 'ohm'}
REASONS = {
    'global_lhs': '保留完整参数覆盖、尾部响应与逆向候选空间',
    'high_frequency_tradeoff': '历史核心命中较高；控制响应重复风险',
    'high_frequency_extension': '小额检验频段外缘，避免低样本证据过度外推',
    'high_frequency_long_channel': '补足具有参数新颖性的长沟道区域',
    'high_peaking': '探索响应多样性；目标核心命中低，限制配额',
    'high_frequency_transition': '补足高频过渡与核心频段',
    'midband_gain_tradeoff': 'OP 与核心命中较均衡，兼顾绝对增益',
    'moderate_peaking': '补足中等峰值及可行工作点',
    'high_frequency': '补足核心与高频响应',
    'dual_objective': 'OP 与目标命中较高，验证双目标区域',
    'low_rlf': '少量检查附加 RC 支路电阻边界',
    'low_clf': '少量检查附加 RC 支路电容下界',
    'high_clf': '少量检查附加 RC 支路电容上界',
    'high_frequency_A': '保持高 OP 可行性的高频路径区域',
    'transition_B': '补足主路径偏置过渡区',
    'mid_high_frequency': '探索中高频，历史样本仅 100 组',
}


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    evidence = read_csv(SOURCE)
    joint = {(r['topology'], r['sampling_group']): r for r in read_csv(JOINT/'sampling_group_evaluation.csv')}
    bounds = read_csv(BOUNDS)
    ev = {(r['topology'], r['sampling_group']): r for r in evidence}
    bd = defaultdict(dict)
    for r in bounds:
        bd[r['topology'], r['sampling_group']][r['parameter']] = r
    quota_rows, bound_rows, evidence_rows, plans, checks = [], [], [], [], []
    for ti, (top, groups) in enumerate(QUOTAS.items()):
        assert sum(groups.values()) == 5000
        manifest = read_csv(ROOT / f'Inverse-main/dataset/setup/stage4/{top}/stage4b/data/sampling_manifest.csv')
        observed = defaultdict(list)
        for r in manifest:
            observed[r['sampling_group']].append(r)
        assert set(groups) == {g for t, g in ev if t == top} == {g for t, g in bd if t == top}
        assert len(manifest) == 4000
        metrics = {r['sample_id']:r for r in read_csv(ROOT / f'Inverse-main/dataset/setup/stage4/{top}/stage4b/data/response_metrics.csv')}
        group_plans = []
        for gi, (group, total) in enumerate(groups.items(), 1):
            e, b, m = ev[top, group], bd[top, group], observed[group]
            assert len(m) == int(e['n']) == int(next(iter(b.values()))['planned_n'])
            blind, dev = total // 10, total - total // 10
            assert total % 10 == 0
            quota_rows.append(dict(topology=top, sampling_group=group,
                stage4b_count=len(m), development_count=dev, blind_count=blind,
                total_count=total, proportion=total/5000,
                stage4b_proportion=len(m)/4000,
                proportion_change_percentage_points=100*(total/5000-len(m)/4000),
                rationale=REASONS[group]))
            ac = sum(r.get('ac_data_pass', '').lower() in ('pass', 'true', '1') for r in m)
            op = sum(r.get('numeric_op_pass', '').lower() in ('pass', 'true', '1') for r in m)
            def distribution(field, multiplier=1):
                vals = sorted(float(metrics[r['sample_id']][field])*multiplier for r in m
                              if r['sample_id'] in metrics and metrics[r['sample_id']].get(field))
                return dict(n=len(vals), p05=vals[int(.05*(len(vals)-1))] if vals else None,
                            median=statistics.median(vals) if vals else None,
                            p95=vals[int(.95*(len(vals)-1))] if vals else None)
            evidence_rows.append({**e, 'stage4b_manifest_n': len(m),
                'ac_valid_n': ac, 'ac_valid_rate': ac/len(m),
                'numeric_op_pass_n': op, 'numeric_op_pass_rate_manifest': op/len(m),
                'peak_frequency_ghz_distribution_json':json.dumps(distribution('peak_frequency_hz',1e-9)),
                'peaking_db_distribution_json':json.dumps(distribution('peaking_db')),
                'peak_gain_db_distribution_json':json.dumps(distribution('peak_gain_db')),
                'same_topology_4b_loo_mag_novel_rate':joint[top,group]['novel_rate_same_B_LOO_mag'],
                'cross_topology_ab_op_mag_novel_rate':joint[top,group]['novel_rate_other_AB_mag_op'],
                'cross_topology_ab_op_joint_novel_rate':joint[top,group]['novel_rate_other_AB_joint_op'],
                'source_evidence_sha256': sha(SOURCE),
                'source_manifest': f'Inverse-main/dataset/setup/stage4/{top}/stage4b/data/sampling_manifest.csv',
                'stage3d_group_error_status': 'not_calculated_uid_alignment_not_verified'})
            specs = {}
            for param, r in b.items():
                lo, hi = float(r['lower']), float(r['upper'])
                assert lo > 0 and lo < hi and param in UNITS
                step = GEOMETRY.get(param)
                if step:
                    assert abs(lo/step-round(lo/step)) < 1e-6
                    assert abs(hi/step-round(hi/step)) < 1e-6
                spec = dict(lower=lo, upper=hi, unit=UNITS[param],
                            distribution=r['scale'], quantization_step=step,
                            continuous_canonical_significant_digits=15 if not step else None)
                specs[param] = spec
                bound_rows.append(dict(topology=top, sampling_group=group, parameter=param,
                    **spec, stage4b_lower=lo, stage4b_upper=hi,
                    change_from_stage4b='unchanged', source=r['scale_source']))
            assert len(specs) == {'SD-CTLE':6,'CTLE-IND':7,'CTLE-RC':8,'CTLE-Path':11}[top]
            group_plans.append(dict(name=group, stage4b_count=len(m),
                development_count=dev, blind_count=blind, total_count=total,
                method='independent_group_lhs', parameter_bounds=specs,
                development_seed=SEEDS[top]*100+gi,
                blind_seed=SEEDS[top]*100+50+gi,
                rationale=REASONS[group],
                bounds_change_from_stage4b='none'))
        plan = dict(topology=top, total_count=5000, development_count=4500,
            blind_test_count=500, sampling_groups=group_plans,
            parameter_bounds={g['name']:g['parameter_bounds'] for g in group_plans},
            group_counts={g['name']:{'development':g['development_count'],
                                      'blind':g['blind_count']} for g in group_plans},
            units='SI', distributions='per_parameter',
            quantization={'geometry_steps_si':GEOMETRY,
                          'continuous_significant_digits':15},
            constraints={'netlist_fixed_fingers':8,'netlist_fixed_multi':1,
                'shared_variables':'preserve_stage4b_topology_mapping',
                'path_aux_bias':'one shared auxiliary source',
                'input_polarity_degrees':[0,180],
                'inductors':'IND shared across exactly two inductors',
                'no_response_filter_during_generation':True},
            random_seeds={'development_base':SEEDS[top],
                          'blind_base':SEEDS[top]*100+50,
                          'rng':'numpy.RandomState(MT19937)'},
            deduplication_rule={'scope':'all_stage4a_stage4b_and_new_same_topology',
                'key':'ordered full SI parameter tuple; geometry as integer ticks; others 15 significant decimal digits',
                'on_collision':'resample same group and stratum; log attempt; abort after 256 retries'},
            blind_split_rule={'freeze_before_development':True,
                'response_based_filtering':False,
                'technical_failure':'retain record; replacement from frozen independent reserve stream',
                'numeric_op_fail':'retain in blind set'},
            provenance={'stage4b_bounds_csv':str(BOUNDS.relative_to(ROOT)).replace('\\','/'),
                'stage4b_bounds_sha256':sha(BOUNDS),
                'step3d_group_evidence_csv':str(SOURCE.relative_to(ROOT)).replace('\\','/'),
                'step3d_group_evidence_sha256':sha(SOURCE)},
            approval_status='pending_review', formal_execution_config=False)
        plans.append(plan)
        checks.append(dict(topology=top, stage4b_manifest_n=len(manifest),
            proposed_total=sum(g['total_count'] for g in group_plans),
            development=sum(g['development_count'] for g in group_plans),
            blind=sum(g['blind_count'] for g in group_plans),
            bound_parameters=sum(len(g['parameter_bounds']) for g in group_plans),
            status='pass'))
    assert sum(p['total_count'] for p in plans) == 20000
    write_csv(OUT/'stage4c_quota_proposal.csv', quota_rows, list(quota_rows[0]))
    write_csv(OUT/'stage4c_parameter_bounds.csv', bound_rows, list(bound_rows[0]))
    write_csv(OUT/'stage4c_group_evidence.csv', evidence_rows, list(evidence_rows[0]))
    (OUT/'stage4c_sampling_plan.json').write_text(json.dumps({
        'schema_version':'stage4c_proposal_v1', 'approval_status':'pending_review',
        'topologies':plans}, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    (OUT/'stage4c_plan_validation.json').write_text(json.dumps({
        'offline_only':True, 'checks':checks, 'four_topology_total':20000,
        'blind_total':2000, 'development_total':18000,
        'sampling_simulation_executed':False,
        'historical_candidate_collision_check':'pending_candidate_generation',
        'netlist_binding_revalidation':'required_before_formal_script',
        'status':'static_pass_with_runtime_checks_pending'}, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
