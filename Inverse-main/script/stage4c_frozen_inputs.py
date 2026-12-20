"""Read-only verification of frozen Stage 4C inputs. Never samples or simulates."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFLIGHT = ROOT / 'dataset/setup/stage4/stage4c_preflight'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify():
    results = read_json(PREFLIGHT / 'preflight_results.json')
    config_path = PREFLIGHT / 'stage4c_preflight_config.json'
    config = read_json(config_path)
    config_hash = sha(config_path)
    specs = {t['topology']: {g['name']: g for g in t['groups']}
             for t in config['topologies']}
    all_uids = set()
    counts = Counter()
    batches = Counter()
    output = {}
    for split, filename, expected_hash in (
        ('development', 'development_manifest.jsonl', results['development_sha256']),
        ('blind', 'private_blind/blind_manifest.jsonl', results['blind_sha256']),
        ('reserve_unscheduled', 'private_blind/reserve_manifest.jsonl', results['reserve_sha256']),
    ):
        path = PREFLIGHT / filename
        if not path.is_file():
            raise ValueError('Missing frozen input %s; expected SHA256 %s' % (filename, expected_hash))
        if sha(path) != expected_hash:
            raise ValueError('Frozen input hash mismatch: ' + filename)
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        for row in rows:
            uid = row['uid']
            if uid in all_uids:
                raise ValueError('Duplicate frozen UID')
            all_uids.add(uid)
            top, group = row['topology'], row['group']
            if row['split'] != split or row['config_sha256'] != config_hash:
                raise ValueError('Frozen identity/config mismatch')
            spec = specs[top][group]
            if set(row['parameters_si']) != set(spec['parameter_bounds']):
                raise ValueError('Frozen parameter fields mismatch')
            for name, value in row['parameters_si'].items():
                bound = spec['parameter_bounds'][name]
                if not bound['lower'] - 1e-20 <= value <= bound['upper'] + 1e-20:
                    raise ValueError('Frozen parameter bound violation')
            counts[top, group, split] += 1
            batches[top, split, row['batch_id']] += 1
        output[split] = {'count': len(rows), 'sha256': expected_hash}
    for top, groups in specs.items():
        for group, spec in groups.items():
            for split, field in [('development', 'development_count'), ('blind', 'blind_count')]:
                if counts[top, group, split] != spec[field]:
                    raise ValueError('Frozen group quota mismatch: ' + top + '/' + group)
        for split, expected in [('development', 9), ('blind', 1)]:
            selected = [n for (t, s, b), n in batches.items() if t == top and s == split]
            if len(selected) != expected or any(n != 500 for n in selected):
                raise ValueError('Frozen batch mismatch: ' + top + '/' + split)
    private_seed = PREFLIGHT / 'private_blind/private_seeds.json'
    if not private_seed.is_file():
        raise ValueError('Missing private seed backup; no regeneration permitted')
    return {'frozen_inputs': 'PASS', 'config_sha256': config_hash, 'manifests': output,
            'simulation_executed': False}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
