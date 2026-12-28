#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VMware 共享目录上的 CTLE-IND 仿真示例。Python 3.6+，仅使用标准库。
把文件放在共享的 Inverse-main 根目录。Linux 在已经配置 Cadence 的普通用户终端运行
    python3 -I ctle_vm.py serve --max-runs 1
Windows 在 Inverse-main 用以下命令检查或复测
    python ctle_vm.py probe
    python ctle_vm.py replay
只想测试通信时，Linux 省略 --max-runs 1。用 Ctrl+C 停止服务。
复测通过后，若要尝试新参数，可在 Linux 重新启动受限服务
    python3 -I ctle_vm.py serve --max-runs 3 --candidates
Windows 运行 python ctle_vm.py simulate candidate.json
也可以在 Windows Python 中调用 from ctle_vm import submit
    result = submit('simulate', params)
    freq_hz, H = read_response(result)
    op_path = result['result_dir'] / 'dc.tsv'
params 是只包含 SPEC 中七个键的字典，使用 SI 单位。probe 会列出参考值。
每次调用等待该任务结束。超时不会取消已提交的任务，先核对结果目录再决定是否重试。
只应在本人控制的可信共享目录中使用。不要将 .ctle_vm/ 加入 Git。
程序只检查数据完整性，不进行完整的 OP 合规性判定，也不运行优化器。
"""
import argparse
import cmath
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent
QUEUE = ROOT / '.ctle_vm'
CASE = 'dataset/setup/inverse/step_c3b/FITTING-C3B-01/CTLE-IND/_work_tmp/fixed/C3B_041'
MAP = 'dataset/setup/stage4/CTLE-IND/stage4b/mapping.il'
ORIGINAL = '/mnt/hgfs/Inverse-main/'
# 固定已核对过的 C3B_041 模板。只接受换行方式不同的副本。
FILES = {
    'input.scs': (CASE + '/input.scs', '10a6e13a5f5bbbac373197dcb2b6d859b457eb00e344c3b1cb39a8655096a611'),
    'fixed.ocn': (CASE + '/fixed.ocn', '66f57869dd28b1a64b54cbf5e95111d2e1269476db7c82f9d45e20e480e65503'),
    'mapping.il': (MAP, 'b5b48426492cc7762b60d84a993a769330c9c055d80745b1562e07ab166df84e'),
}
# 采用既有 Stage 4B 的 CTLE-IND 范围，未替代具体实验的 B1/B2 限制。
SPEC = {
    'w_finger_m': ('W', 3e-7, 2.7e-6, 1e-8), 'l_m': ('L', 3e-8, 2.16e-7, 1e-9),
    'rl_ohm': ('RL', 75, 600, None), 'rs_ohm': ('Rs', 50, 1000, None),
    'cs_f': ('CS', 1e-14, 3e-13, None), 'ibias_a': ('ibias', 1e-4, .0015, None),
    'ind_h': ('IND', 2e-10, 3.6e-9, None),
}

def check(test, msg):
    if not test:
        raise ValueError(msg)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def publish(path, data):
    if not isinstance(data, bytes):
        data = (json.dumps(data, ensure_ascii=True, allow_nan=False, indent=2) + '\n').encode()
    tmp = path.with_name('.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('xb') as stream:
        stream.write(data)
    os.replace(str(tmp), str(path))

def load(path):
    check(not path.is_symlink() and path.is_file() and path.stat().st_size <= 65536,
          'Missing or invalid JSON: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8-sig'))

def validate(params):
    check(type(params) is dict and set(params) == set(SPEC), 'Expected exactly: ' + ', '.join(sorted(SPEC)))
    for key, (_, lo, hi, step) in SPEC.items():
        x = params[key]
        check(type(x) in (int, float) and lo <= x <= hi, '%s outside [%g, %g]' % (key, lo, hi))
        if step:
            check(abs(x / step - round(x / step)) < 1e-6, '%s off grid %g' % (key, step))

def inspect_vm():
    files, issues = {}, []
    tools = {name: shutil.which(name) for name in ('spectre', 'ocean')}
    for name, path in tools.items():
        if not path:
            issues.append(name + ' not in PATH')
    for name, (rel, sha) in FILES.items():
        try:
            buf = (ROOT / rel).read_bytes().replace(b'\r\n', b'\n').rstrip(b'\n') + b'\n'
            check(digest(buf) == sha, 'Template differs: ' + rel)
            files[name] = buf.decode('utf-8')
        except (ValueError, OSError) as e:
            issues.append(str(e))
    example = {}
    if 'input.scs' in files:
        deck = files['input.scs']
        pdk = Path(re.search(r'(?m)^include "([^"]+)"', deck).group(1))
        if not pdk.is_file() or not os.access(str(pdk), os.R_OK):
            issues.append('PDK file not readable: ' + str(pdk))
        line = next(t for t in deck.splitlines() if t.startswith('parameters '))
        fields = dict(token.split('=', 1) for token in line.split()[1:])
        example = {k: float(fields[v[0]]) for k, v in SPEC.items()}
        validate(example)
    info = dict(tools=tools, issues=issues, ready_for_trial=not issues, license_checked=False,
                example_parameters_si=example, historical_ac_present=(ROOT / CASE / 'ac.tsv').is_file())
    return info, files

def prepare(work, files, params):
    deck = files['input.scs']
    if params is not None:
        validate(params)
        for key, (var, _, _, _) in SPEC.items():
            pattern = r'(?m)(^parameters [^\n]*?\b' + var + r'=)[^\s]+'
            deck, n = re.subn(pattern, lambda m: m.group(1) + format(params[key], '.17g'), deck)
            check(n == 1, 'Unexpected declaration of ' + var)
    # 仅在新建的 Linux 临时目录中运行，绝不让 OCEAN 写回旧实验。
    here = str(work)
    check(re.fullmatch(r'/[a-zA-Z0-9_./-]+', here), 'Unsafe local path')
    ocn = files['fixed.ocn']
    check(ocn.count(ORIGINAL + CASE) == 2 and ocn.count(ORIGINAL + MAP) == 1, 'Unexpected OCN')
    ocn = ocn.replace(ORIGINAL + CASE, here).replace(ORIGINAL + MAP, here + '/mapping.il')
    check(ORIGINAL not in ocn, 'Old output path found')
    for name, value in [('fixed.ocn', ocn), ('input.scs', deck), ('mapping.il', files['mapping.il'])]:
        (work / name).write_bytes(value.encode())
    return digest(deck.encode())

def execute(work, command, output, timeout):
    # 不调用 shell，不从请求接收命令、文件路径或脚本。
    with (work / output).open('xb') as log:
        child = subprocess.Popen(command, cwd=str(work), stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=timeout)
        except BaseException:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                pass
            raise
    check(code == 0, 'Exit code %d, see %s' % (code, work / output))

def ac_rows(path):
    with path.open(encoding='utf-8') as inp:
        for i, line in enumerate(inp):
            v = list(map(float, line.split()))
            check(i < 1201 and len(v) == 12 and all(map(math.isfinite, v)), 'Invalid AC row %d' % i)
            f = 10 ** (5 + i / 200.0)
            check(all(abs(x - f) <= f * 1e-8 for x in v[::3]), 'Frequency mismatch at %d' % i)
            ip, im, op, om = [complex(v[k], v[k+1]) for k in (1, 4, 7, 10)]
            check(abs(ip - .5) <= 5.01e-7 and abs(im + .5) <= 5.01e-7 and abs(ip-im-1) <= 1.001e-6,
                  'Unexpected differential AC excitation')
            h = (op - om) / (ip - im)
            check(math.isfinite(abs(h)) and abs(h) > 0, 'Cannot compute gain or phase')
            yield v[0], h

def read_ac(path):
    rows = list(ac_rows(path))
    check(len(rows) == 1201, 'Expected 1201 AC points, got %d' % len(rows))
    return rows

def extract(work, job, replay):
    check((work / 'extracted.txt').read_text().strip() == 'pass', 'OCEAN did not finish')
    check(not (work / 'extraction.log').read_text().strip(), 'OCEAN extraction diagnostics present')
    raw = (work / 'dc.tsv').read_bytes()
    dc = dict(line.split('\t', 1) for line in raw.decode().splitlines())
    check(dc.get('dc_analysis') == dc.get('ac_analysis') == '1', 'Incomplete DC or AC')
    required = ['vdd_v', 'vin_p_v', 'vin_n_v', 'vout_p_v', 'vout_n_v', 'i_vdd_a', 'i_bias1_a', 'i_bias2_a']
    required += [m + '.' + k for m in ('M2', 'M3') for k in
                 ('id', 'gm', 'gds', 'vgs', 'vds', 'vth', 'vdsat', 'region', 'cgs', 'cgd', 'cdb')]
    for k in required:
        check(k in dc and math.isfinite(float(dc[k])), 'OP missing or invalid: ' + k)
    rows = read_ac(work / 'ac.tsv')
    buf = io.StringIO()
    buf.write('frequency_hz,H_real,H_imag,gain_db,phase_deg\n')
    for freq, h in rows:
        buf.write('%.17g,%.17g,%.17g,%.17g,%.17g\n' %
                  (freq, h.real, h.imag, 20 * math.log10(abs(h)), math.degrees(cmath.phase(h))))
    data = {'response.csv': buf.getvalue().encode(), 'dc.tsv': raw}
    result = dict(points=1201, sha256={k: digest(v) for k, v in data.items()},
                  op_acceptance='not_assessed', phase='principal degrees')
    if replay:
        ref = ROOT / CASE / 'ac.tsv'
        result['reference'] = 'not available'
        if ref.is_file():
            old = read_ac(ref)
            result['reference'] = 'C3B_041/ac.tsv'
            result['max_abs_delta_H'] = max(abs(y[1]-x[1]) for x, y in zip(rows, old))
            result['max_abs_delta_db'] = max(abs(20*math.log10(abs(y[1])/abs(x[1]))) for x,y in zip(rows,old))
            result['max_abs_delta_phase_deg'] = max(abs(math.degrees(cmath.phase(y[1]/x[1]))) for x,y in zip(rows,old))
    for name, value in data.items():
        publish(job / name, value)
    return result

def run_one(job, info, files, params):
    work = Path(tempfile.mkdtemp(prefix='ctle_ind_', dir='/tmp'))
    print('Local diagnostics:', work, flush=True)
    try:
        start = time.monotonic()
        sha = prepare(work, files, params)
        tools = info['tools']
        execute(work, [tools['spectre'], 'input.scs', '-format', 'psfbin', '-raw', 'psf',
                       '+log', 'spectre.log'], 'console.log', 900)
        check(all((work / 'psf' / f).stat().st_size > 0 for f in
                  ('logFile', 'dcOp.dc', 'acResp.ac', 'dcOpInfo.info')), 'Incomplete PSF')
        sim_time = time.monotonic() - start
        execute(work, [tools['ocean'], '-nograph', '-restore', str(work / 'fixed.ocn')],
                'ocean_console.log', 600)
        elapsed = time.monotonic() - start
        result = extract(work, job, params is None)
        result.update(deck_sha256=sha, parameters_si=params if params is not None else info['example_parameters_si'],
                      spectre_s=sim_time, ocean_s=elapsed-sim_time, linux_work_dir=str(work))
        return result
    except Exception as e:
        raise RuntimeError('%s. Inspect %s in Linux.' % (e, work)) from e

def valid_id(s):
    return isinstance(s, str) and re.fullmatch('[a-f0-9]{32}', s)

def serve(limit, candidates, idle):
    check(sys.platform.startswith('linux'), 'Run serve in the Linux VM')
    check(limit >= 0 and idle > 0, 'Bad session limit')
    import fcntl
    lock_dir = Path.home() / '.ctle_vm'
    lock_dir.mkdir(mode=0o700, exist_ok=True)
    with (lock_dir / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sid = uuid.uuid4().hex
        folder = QUEUE / sid
        folder.mkdir(parents=True)
        if not (QUEUE / '.gitignore').exists():
            publish(QUEUE / '.gitignore', b'*\n')
        publish(QUEUE / 'active.json', {'session': sid})
        print('READY', folder, 'budget', limit, 'new parameters', candidates, flush=True)
        left = limit
        seen = set()
        last = time.monotonic()
        try:
            while time.monotonic() - last < idle:
                for job in sorted(folder.iterdir()):
                    if (not valid_id(job.name) or job.name in seen or job.is_symlink()
                            or not (job / 'request.json').is_file()):
                        continue
                    seen.add(job.name)
                    result = dict(job=job.name, session=sid, ok=False)
                    try:
                        req = load(job / 'request.json')
                        check(type(req) is dict and set(req) == {'mode','params','job','session'} and
                              req['session'] == sid and req['job'] == job.name, 'Invalid request')
                        mode, params = req['mode'], req['params']
                        check(mode in ('probe','replay','simulate'), 'Unsupported operation')
                        if mode == 'simulate':
                            check(candidates, 'New parameters require --candidates on Linux')
                            validate(params)
                        else:
                            check(params is None, 'Unexpected parameters')
                        print(job.name, mode, flush=True)
                        info, files = inspect_vm()
                        result['mode'] = mode
                        if mode == 'probe':
                            result.update(info, remaining_runs=left, candidates_allowed=candidates and left > 0)
                        else:
                            check(left > 0, 'Probe-only session. Set --max-runs on Linux to permit simulation.')
                            check(not info['issues'], ' | '.join(info['issues']))
                            left -= 1
                            publish(job / 'running.json', {'mode':mode, 'remaining_runs':left})
                            result.update(run_one(job, info, files, params))
                        result['ok'] = True
                    except Exception as e:
                        result['error'] = str(e)
                        print('ERROR:', e, flush=True)
                    except KeyboardInterrupt:
                        result['error'] = 'Linux worker interrupted'
                        publish(job / 'result.json', result)
                        raise
                    publish(job / 'result.json', result)
                    last = time.monotonic()
                    if limit > 0 and left == 0:
                        return
                time.sleep(.4)
        finally:
            publish(folder / 'closed.json', {'closed':True})
            print('Session ended.', flush=True)

def submit(mode, params=None, timeout=None):
    """Windows side. Blocks for one request. A timeout does not cancel a queued job."""
    check(mode in ('probe','replay','simulate'), 'Unknown command')
    if mode == 'simulate':
        validate(params)
    else:
        check(params is None, 'Unexpected parameters')
    timeout = (30 if mode == 'probe' else 1600) if timeout is None else timeout
    check(timeout > 0, 'Expected positive timeout')
    active = QUEUE / 'active.json'
    check(active.is_file(), 'No Linux worker visible. Check the shared folder and start serve on Linux.')
    sid = load(active)['session']
    check(valid_id(sid), 'Invalid session ID')
    folder = QUEUE / sid
    check(not folder.is_symlink() and not (folder / 'closed.json').exists(), 'Start a new Linux session.')
    job = folder / uuid.uuid4().hex
    job.mkdir()
    print('Request:', job, flush=True, file=sys.stderr)
    publish(job / 'request.json', dict(mode=mode, params=params, session=sid, job=job.name))
    end = time.monotonic() + timeout
    out = job / 'result.json'
    while not out.is_file():
        if time.monotonic() > end:
            raise TimeoutError('Check %s before retrying. The job may still run.' % job)
        if (folder / 'closed.json').exists() or load(active)['session'] != sid:
            time.sleep(.6)
            check(out.is_file(), 'Worker session ended. Inspect %s before retrying.' % job)
            break
        time.sleep(.4)
    result = load(out)
    check(result['job'] == job.name and result['session'] == sid, 'Foreign result')
    check(result.get('ok') is True, result.get('error', 'Failed job'))
    check(result['mode'] == mode, 'Mismatched mode')
    if mode != 'probe':
        check(result.get('points') == 1201, 'Missing AC points')
        if mode == 'simulate':
            check(result['parameters_si'] == params, 'Parameters mismatch')
        for name in ('response.csv', 'dc.tsv'):
            check(digest((job / name).read_bytes()) == result['sha256'][name], 'Transfer mismatch: ' + name)
    result['result_dir'] = job
    return result

def read_response(result):
    """Read a verified submit() result into two plain Python lists of Hz and complex H."""
    path = result['result_dir'] / 'response.csv'
    raw = path.read_bytes()
    check(digest(raw) == result['sha256']['response.csv'], 'Response changed after collection')
    rows = raw.decode('ascii').splitlines()
    check(len(rows) == 1202 and rows[0] == 'frequency_hz,H_real,H_imag,gain_db,phase_deg', 'Unexpected CSV')
    f, h = [], []
    for line in rows[1:]:
        hz, real, imag, _, _ = map(float, line.split(','))
        f.append(hz)
        h.append(complex(real, imag))
    return f, h

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ap.add_subparsers(dest='mode')
    worker = modes.add_parser('serve', help='Linux only. No simulation allowed by default.')
    worker.add_argument('--max-runs', type=int, default=0, help='Number of permitted simulation attempts')
    worker.add_argument('--candidates', action='store_true', help='Allow new numeric CTLE-IND parameters')
    worker.add_argument('--idle', type=int, default=1800, help='Stop after this many idle seconds')
    modes.add_parser('probe', help='Verify round trip, tools and template. Does not check out a license.')
    modes.add_parser('replay', help='Request one fresh C3B_041 simulation')
    modes.add_parser('simulate', help='One new parameter set, 7 numeric keys').add_argument('json_file', type=Path)
    args = ap.parse_args()
    if args.mode == 'serve':
        serve(args.max_runs, args.candidates, args.idle)
    elif args.mode:
        data = load(args.json_file) if args.mode == 'simulate' else None
        result = submit(args.mode, data)
        print(json.dumps(result, indent=2, default=str))
        if args.mode == 'probe' and not result['ready_for_trial']:
            sys.exit(2)
    else:
        ap.print_help()

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        sys.exit('ctle_vm: ' + str(exc))
