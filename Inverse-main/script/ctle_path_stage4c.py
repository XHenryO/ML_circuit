"""Stage 4C ctle_path adapter for the unchanged Stage 4B circuit and extractors."""
import copy
import hashlib
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

from stage4c_batch_support import (
    BatchDriver, atomic, compare_mapping, frozen, guarded_cli, quiet, read_json, require, save,
)

import re
import shutil
import tempfile

import ctle_multi_path_lhs as core
import ctle_path_stage4b as stage4b

PREFIX = 'PATH_4C'
CORE_DEPENDENCIES = ('ctle_multi_path_lhs.py', 'ctle_multi_path_v03.json', 'ctle_path_stage4b_v01.json')
PREVIOUS_TRANSPORT = {
    'ctle_path_stage4c.ocn': '6f89548749469af5fea20713c25796595e5d03872be4822fd818a916fd3e1a15',
    'ctle_path_stage4c.py': '90fc4cdf38c31eee3d186eb7e6763e2ff6f9d8a6128aa755f7e6bd580aa5e15c',
}
cadence_env = core.cadence_env
render = core.render
collect = core.collect
numeric = stage4b.validate_op

def configure(config):
    core.CFG = config

def prepare(source, config, topology, expected):
    configure(config)
    mapped = copy.deepcopy(topology)
    lines, names, includes = core.prepare_netlist(source, mapped)
    compare_mapping(mapped, topology, includes, expected)
    for key in ('mirror_pairs', 'passive_elements', 'bias_sources'):
        if mapped[key] != topology[key]:
            raise ValueError('CTLE-Path Stage 4B mapping differs: ' + key)
    return lines, names

def raw_directory(work, cid):
    return work / 'CTLE_Work' / core.SECTION / cid

def metrics(cid, response):
    return stage4b.metrics(cid, response, 'pass')

def complete_op(mos, circuit, topology):
    return (all(m.get(key) is not None for m in mos for key in stage4b.MOS_REQUIRED)
            and all(circuit.get(key) is not None for key in stage4b.HEADERS['circuit_op']
                    if key not in ('i_ibias1_a', 'i_ibias2_a', 'i_ibiass1_a', 'i_ibiass2_a'))
            and all(circuit.get(b['csv_field']) is not None for b in topology['bias_sources'])
            and circuit.get('i_ibiass2_a') is None)

def recover(path):
    if stage4b.active_in(path):
        raise ValueError('Previous sample process still active')
    log = path / 'spectre.log'
    done = re.search(r'Spectre\s+(?:completes|completed)\s+with\s+(\d+)\s+errors?',
                     log.read_text(errors='replace') if log.exists() else '', re.I)
    if done or (path / 'psf').is_dir():
        status = ('completed' if done and int(done[1]) == 0 else
                  'sim_error' if done else 'interrupted_unknown')
        save(path / 'execution.json', dict(status=status, seconds=None,
                                           returncode=0 if status == 'completed' else None, recovered=True))
    elif log.exists() or (path / 'console.log').exists():
        prior = Path(tempfile.mkdtemp(prefix='interrupted_attempt_', dir=str(path)))
        for file in (log, path / 'console.log'):
            if file.exists():
                shutil.move(str(file), str(prior / file.name))

def simulate(path, output):
    # Use the verified Path simulator with a single locked point in its native directory layout.
    work = path.parent.parent.parent
    core.batch_plan = lambda _work: dict(sample_count=1, samples=[read_json(path / 'parameters.json')])
    stage4b.directory = lambda _batch, _index: path
    stage4b.batch_path = lambda _batch: work
    with redirect_stdout(sys.stderr):
        stage4b.simulate('stage4c', 1)


def write_ocean_reply(work, lines):
    """The reply file is read only after the worker has exited successfully."""
    require(bool(lines) and lines[0] in ('done', 'continue', 'extract'),
            'Invalid Path worker action')
    if lines[0] == 'extract':
        require(len(lines) == 2 and Path(lines[1]).is_absolute()
                and work.resolve() in Path(lines[1]).resolve().parents,
                'Invalid Path extraction directory')
    else:
        require(len(lines) == 1, 'Unexpected Path worker reply')
    # SKILL strings use escaped quotes and backslashes. Reject any control
    # characters before emitting the small, fixed list expression.
    require(not any(ord(ch) < 32 for line in lines for ch in line), 'Invalid Path reply characters')
    quoted = ['"' + line.replace('\\', '\\\\').replace('"', '\\"') + '"' for line in lines]
    atomic(work / '.ocean_reply.il', ('ctle4cReply=list(' + ' '.join(quoted) + ')\n').encode('utf-8'))


def ocean_worker(adapter, config, args):
    split, batch_id = os.environ['CTLE4C_SPLIT'], os.environ['CTLE4C_BATCH']
    driver = BatchDriver(adapter, config, split)
    driver.check_paths()
    require(str(driver.out) == os.environ['CTLE4C_OUTPUT'], 'Path worker output mismatch')
    os.umask(0o077 if split == 'blind' else 0o022)
    reply = io.StringIO()
    with redirect_stdout(reply):
        driver.worker(args[0], batch_id, args[1:])
    write_ocean_reply(driver.work(batch_id), reply.getvalue().splitlines())


def adopt_previous_transport(adapter, config, split):
    driver = BatchDriver(adapter, config, split)
    lock_file = driver.out / '_locked.json'
    if not lock_file.is_file():
        return
    current = driver.code_hashes()
    previous = dict(current, **PREVIOUS_TRANSPORT)
    if read_json(lock_file)['code_sha256'] != previous:
        return  # The normal driver still rejects unknown changes.
    import fcntl
    lockdir = Path(tempfile.gettempdir()) / ('ctle_stage4c_locks_%d' % os.getuid())
    lockdir.mkdir(mode=0o700, exist_ok=True)
    require(lockdir.is_dir() and not lockdir.is_symlink() and lockdir.stat().st_uid == os.getuid()
            and not lockdir.stat().st_mode & 0o077, 'Unsafe or missing Stage 4C runtime lock directory')
    lock_name = hashlib.sha256(str(driver.out.resolve()).encode('utf-8')).hexdigest() + '.lock'
    with (lockdir / lock_name).open('a+') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        quiet(driver.out)
        record = read_json(lock_file)
        if record['code_sha256'] != previous:
            return  # Another invocation may already have migrated it.
        plan = frozen(driver.spec, split)
        # Validate all the usual metadata and frozen inputs against the recognized
        # prior code identity. Update only the code fingerprint, never the PSF/state.
        driver.code_hashes = lambda: previous
        driver.check_metadata(plan)
        record['code_sha256'] = current
        save(lock_file, record)
        print('Updated CTLE-Path OCEAN reply protocol. Existing checkpoints retained.', flush=True)


if __name__ == '__main__':
    adapter = sys.modules[__name__]
    config = Path(__file__).with_name('ctle_path_stage4c_v01.json')
    args = sys.argv[1:]
    try:
        if args and args[0] == '_path_worker':
            ocean_worker(adapter, config, args[1:])
        else:
            maintenance = ('preflight', 'status', 'verify', 'finalize', 'cleanup', '_worker', '-h', '--help')
            if not any(arg in maintenance for arg in args):
                adopt_previous_transport(adapter, config, 'blind' if '--blind' in args else 'development')
            sys.exit(guarded_cli(adapter, config, args))
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print('%s Stage 4C: %s' % (PREFIX, error), file=sys.stderr)
        sys.exit(2)
