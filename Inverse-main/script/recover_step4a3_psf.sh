#!/usr/bin/env bash
# Optional single-PSF rescue for two interrupted Step 4A.3 jobs. Never launches Spectre.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
unset CTLE_NETLIST CTLE_PORTS_JSON CTLE_MULTI_PATH_OUTPUT CTLE_REEXTRACT
unset CTLE_MULTI_PATH_LHS_BATCH CTLE_LHS_SAMPLES CTLE_LHS_SEED
if [[ ${LD_LIBRARY_PATH+x} ]]; then export CTLE_CADENCE_LD_LIBRARY_PATH="$LD_LIBRARY_PATH"; fi
if [[ ${LD_PRELOAD+x} ]]; then export CTLE_CADENCE_LD_PRELOAD="$LD_PRELOAD"; fi
exec env -u LD_LIBRARY_PATH -u LD_PRELOAD "${CTLE_PYTHON:-python3}" -B - "$@" <<'PY'
import argparse
import copy
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path('script').resolve()))
import inverse_step4a3 as core
from stage4c_batch_support import atomic, hash_files, quiet, read_json, require, sha

CASES = {
    'sd_ctle': (26, 'S4A2_20261220T160139Z_B2_013_2000_1'),
    'ctle_ind': (35, 'S4A2_20261220T160139Z_B2_038_2000_2'),
}
PSF = ['logFile', 'acResp.ac', 'dcOp.dc', 'dcOpInfo.info']
INPUTS = ['parameters.json', 'input.scs', 'execution.json', 'spectre.log', 'console.log']
OUTPUTS = ['extraction.log', 'ac.tsv', 'dc.tsv', 'extracted.txt']


def check(d, rows, slot, cid):
    out = d.out
    require(out.resolve() == out and out.is_dir() and
            not any(p.is_symlink() for p in out.rglob('*')), 'Missing or redirected run')
    expected = dict(manifest_sha256=core.DIGEST, scripts=d.code_hashes(),
                    driver=sha(Path(core.__file__).resolve()),
                    reference=d.spec['reference_sha256'], schema=d.schema)
    require(read_json(out/'identity.json') == expected and sha(core.DEFAULT) == core.DIGEST,
            'Original run inputs changed')
    require(not (out/'data').exists() and not (out/'summary.json').exists(), 'Already published')
    for c in rows[:slot]:
        prev = c['candidate_uid']
        require(not core.checked_record(d.raw('fixed', prev), prev)['technical_reason'],
                'Unexpected earlier failure: ' + prev)
    case = rows[slot]
    require(case['candidate_uid'] == cid, 'Wrong candidate')
    loc = d.raw('fixed', cid)
    require(not any((loc/f).exists() for f in ('record.json', 'ocean_done.json', 'response.npy'))
            and not d.raw('retry', cid).exists(), 'Already processed. Use the original launcher.')
    state = read_json(loc/'execution.json')
    require(state['status'] == 'completed' and state['returncode'] == 0, 'Spectre did not complete')
    point = dict(case['parameters_si'], sample_id=cid)
    deck = d.adapter.render(d.lines, d.names, point, d.topology)
    require((loc/'input.scs').read_bytes() == deck.encode('utf8') and
            (loc/'parameters.json').read_bytes() == core.base.canonical([point]), 'SI or deck changed')
    require(all((loc/'psf'/f).stat().st_size > 0 for f in PSF), 'Missing PSF data')
    return loc, point, (hash_files(loc, INPUTS), hash_files(loc/'psf', PSF), sha(d.reference/'mapping.il'))


def stage(d, loc, work, hashes):
    for name in INPUTS:
        shutil.copyfile(str(loc/name), str(work/name))
    (work/'psf').mkdir()
    for name in PSF:
        shutil.copyfile(str(loc/'psf'/name), str(work/'psf'/name))
    shutil.copyfile(str(d.reference/'mapping.il'), str(work/'mapping.il'))
    require((hash_files(work, INPUTS), hash_files(work/'psf', PSF), sha(work/'mapping.il')) == hashes,
            'Local copy mismatch')
    local = copy.copy(d)
    local.reference = work
    # Retain the original output owner marker and inherited process lock.
    script = core.ocean_script(local, [work])
    require('ctleStage4C(' not in script and script.count('result=errset(ctleExtract(') == 1,
            'Wrong OCEAN dispatcher')
    return local


def validate_and_copy(d, loc, work, point):
    require((work/'extracted.txt').read_text().strip() == 'pass' and
            read_json(work/'ocean_done.json')['marker'] == sha(work/'extracted.txt'),
            'Extraction did not pass')
    rec = core.collect(d, work, point, 1)
    require(not rec['technical_reason'], 'Invalid AC/OP: ' + str(rec['technical_reason']))
    # Commit the original OCEAN completion marker last. The stock launcher collects again.
    audit = Path(tempfile.mkdtemp(prefix='local_extract_', dir=str(loc)))
    for name in ('fixed.ocn', 'ocean_console.log'):
        shutil.copyfile(str(work/name), str(audit/name))
    for name in OUTPUTS:
        if (loc/name).exists():
            shutil.copyfile(str(loc/name), str(audit/('previous_' + name)))
    for name in OUTPUTS:
        atomic(loc/name, (work/name).read_bytes())
    require(hash_files(loc, OUTPUTS) == hash_files(work, OUTPUTS), 'Copy-back failed')
    atomic(loc/'ocean_done.json', (work/'ocean_done.json').read_bytes())


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('stem', choices=sorted(CASES))
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--offline', action='store_true')
    mode.add_argument('--extract', action='store_true')
    args = p.parse_args()
    slot, cid = CASES[args.stem]
    d, rows = core.prepare(args.stem, core.DEFAULT, True)
    if args.offline:
        loc, point, hashes = check(d, rows, slot, cid)
        with tempfile.TemporaryDirectory(prefix='psftest-') as temp:
            stage(d, loc, Path(temp), hashes)
        print('OFFLINE OK', cid, 'No Cadence process started.')
        return
    require(sys.platform.startswith('linux') and shutil.which('ocean'), 'Linux OCEAN required')
    import fcntl
    require(d.out.resolve() == d.out and not (d.out/'.lock').is_symlink(), 'Unsafe lock')
    with (d.out/'.lock').open('r+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        quiet(d.out)
        loc, point, hashes = check(d, rows, slot, cid)
        work = Path(tempfile.mkdtemp(prefix='s4psf-', dir='/tmp'))
        print('OCEAN only:', cid, 'Local diagnostics:', work, flush=True)
        local = stage(d, loc, work, hashes)
        core.extract(local, work, lock)
        quiet(d.out)
        require(check(d, rows, slot, cid)[2] == hashes, 'Original PSF changed')
        validate_and_copy(d, loc, work, point)
        print('Extraction verified. Resume: bash script/run_' + args.stem + '_inverse_step4a3.sh')


if __name__ == '__main__':
    try:
        main()
    except BlockingIOError:
        sys.exit('Run locked. Wait for previous driver and OCEAN to exit.')
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        sys.exit('PSF rescue stopped: ' + str(exc))
PY
