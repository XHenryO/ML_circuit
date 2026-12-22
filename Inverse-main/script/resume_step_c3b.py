"""C3B recovery supervisor. Leave the signed driver and checkpoint identities intact."""
import argparse
import copy
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import time

import inverse_step_c3b as core
from stage4c_batch_support import active, quiet, read_json, require, sha

HELPER = core.HERE / 'recover_step_c3b_psf.sh'
CRASH = re.compile(r'Process was terminated with SIG(?:SEGV|ABRT) signal|'
                   r'Virtuoso \(R\) has encountered a fatal internal application error|'
                   r'double free or corruption')
DELAYS = (0, 5, 15)


def crashed(log):
    return log.is_file() and bool(CRASH.search(log.read_text(errors='replace')))


def verify_ocn(driver, loc):
    # A Windows read-only audit must reconstruct the original POSIX paths.
    # The production Linux check always compares against the actual run location.
    d = copy.copy(driver)
    path = loc
    text = (loc/'fixed.ocn').read_text(encoding='utf8')
    if os.name == 'nt' and text != core.ocean_script(driver, [loc]):
        match = re.search(r'^\s*load\("(/[^"]+)"\)', text, re.M)
        require(match, 'Missing mapping.il path')
        ref = driver.reference.relative_to(core.ROOT)
        root = PurePosixPath(match.group(1)).parents[len(ref.parts)]
        d.reference = root/ref.as_posix()
        path = root/loc.relative_to(core.ROOT).as_posix()
    require(text == core.ocean_script(d, [path]), 'Existing OCN changed: '+str(loc))


def next_crash(d, rows):
    out = d.out
    require(out.is_dir() and out.resolve() == out and
            not any(p.is_symlink() for p in out.rglob('*')), 'Missing or redirected C3B run')
    require(read_json(out/'identity.json') == core.identity_for(d), 'Run inputs changed')
    if (out/'data').exists():
        core.verify_data(d, rows, out/'data')
        return None
    for c in rows:
        cid = c['simulation_uid']
        for batch in ('fixed', 'retry'):
            loc = d.raw(batch, cid)
            if (loc/'record.json').exists():
                core.check_existing(d, loc, c)
                rec = core.checked_record(loc, cid)
                if not rec['technical_reason']:
                    break
                continue
            # A newly completed OCEAN marker belongs to the original collector.
            if (loc/'ocean_done.json').exists():
                core.check_extraction(loc)
                return None
            if not crashed(loc/'ocean_console.log'):
                return None
            require(not (loc/'response.npy').exists(), 'Orphan response '+cid)
            state = read_json(loc/'execution.json')
            require(state['status']=='completed' and state['returncode']==0 and
                    re.search(r'spectre completes with 0 errors?\b',
                              (loc/'spectre.log').read_text(errors='replace'), re.I),
                    'Spectre completion unconfirmed '+cid)
            core.check_existing(d, loc, c)
            verify_ocn(d, loc)
            require(core.psf_signature(loc)==read_json(loc/'psf_sha256.json'), 'PSF changed '+cid)
            print('[%s] %s/%s: Spectre complete, PSF verified, OCEAN crash.' %
                  (d.top, cid, batch), flush=True)
            return loc, batch
    return None


def rescue(stem, loc, batch, invoke):
    # Only a NEW local OCEAN crash permits another rescue. A bad PSF, missing
    # license, invalid AC/OP, busy lock or user interruption stops immediately.
    require(sha(HELPER)=='e276bce32d79bff397e764845bd0296493e34ef895d9aead3cc57b7bebd5b655',
            'Recovery helper changed')
    for attempt, delay in enumerate(DELAYS, 1):
        print('%s local PSF extraction %d/%d, no Spectre launch, delay=%ds' %
              (loc.name, attempt, len(DELAYS), delay), flush=True)
        time.sleep(delay)
        before = set(loc.glob('extract_*.json'))
        rc = invoke(['bash', str(HELPER), stem, loc.name, '--batch', batch, '--extract'])
        if rc == 0:
            core.check_extraction(loc)
            require((loc/'extracted.txt').read_text().strip()=='pass', 'Extraction missing')
            print(loc.name, 'verified. Continuing the original driver.', flush=True)
            return
        new = set(loc.glob('extract_*.json')) - before
        require(len(new)==1 and not (loc/'ocean_done.json').exists(),
                'Recovery stopped. Check the message above for '+loc.name)
        event = read_json(new.pop())
        work = Path(event['local'])
        require(event['mode']=='manual' and work.parent==Path('/tmp') and
                work.name.startswith('s4psf-') and not work.is_symlink() and
                crashed(work/'ocean_console.log'), 'Check '+str(work/'ocean_console.log'))
        print('OCEAN crashed again. Diagnostics retained:', work, flush=True)
    raise ValueError('OCEAN recovery limit reached for '+loc.name+'. Original PSF retained.')


def supervise(stem, d, rows, invoke):
    launcher = core.HERE/('run_'+stem+'_inverse_step_c3b.sh')
    require(not active(d.out/'_owner.json'), 'Original driver still active')
    quiet(d.out)
    core.status(d, rows)
    pending = next_crash(d, rows)
    seen = set()
    while True:
        if pending:
            loc, batch = pending
            require(loc not in seen, 'Repeated failure at '+str(loc))
            seen.add(loc)
            rescue(stem, loc, batch, invoke)
        rc = invoke(['bash', str(launcher), 'run'])
        if not rc:
            return
        require(rc > 0 and not active(d.out/'_owner.json'), 'Driver interrupted or busy')
        quiet(d.out)
        pending = next_crash(d, rows)
        require(pending is not None, 'Driver stopped outside OCEAN crash recovery, exit %s' % rc)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('stem', choices=core.STEMS)
    parser.add_argument('action', nargs='?', choices=('check','run'), default='check')
    args = parser.parse_args()
    d, rows = core.prepare(args.stem, core.DEFAULT, True)
    if args.action=='check':
        core.status(d, rows)
        item = next_crash(d, rows)
        print('CHECK ONLY:', item[0].name if item else 'no pending OCEAN crash')
        return
    require(sys.platform.startswith('linux'), 'Use Linux for run')
    import fcntl
    # Serialize cooperating C3B recovery launches on this Linux account.
    # The stock driver/helper also take the original topology lock.
    name = '/tmp/ctle-c3b-resume-%d.lock' % os.getuid()
    fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid(), 'Unsafe queue lock')
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Waiting for another C3B topology to finish. Please keep this terminal open.', flush=True)
            fcntl.flock(fd, fcntl.LOCK_EX)
        def invoke(command):
            return subprocess.call(command, cwd=str(core.ROOT), pass_fds=(fd,))
        supervise(args.stem, d, rows, invoke)
    finally:
        os.close(fd)


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit('Interrupted. Wait for children to exit before resuming.')
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as exc:
        sys.exit('C3B resume: '+str(exc))
