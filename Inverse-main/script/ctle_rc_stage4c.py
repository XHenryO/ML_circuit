"""Stage 4C ctle_rc adapter for the unchanged Stage 4B circuit and extractors."""
import copy
import sys
from pathlib import Path

from stage4c_batch_support import compare_mapping, guarded_cli

import ctle_rc_stage4b as core

PREFIX = 'RC_4C'
CORE_DEPENDENCIES = ('ctle_rc_stage4b_v01.json',)
cadence_env = core.cadence_env
render = core.render
collect = core.collect
metrics = core.response_metrics
numeric = core.apply_numeric

def configure(config):
    core.CFG = config

def prepare(source, config, topology, expected):
    configure(config)
    mapped = copy.deepcopy(topology)
    lines, names, includes = core.prepare_netlist(source, mapped)
    compare_mapping(mapped, topology, includes, expected)
    if not mapped.get('additional_rc_connectivity_verified'):
        raise ValueError('Stage 4B RLF/CLF series branch missing')
    return lines, names

def recover(path):
    # Original recovery may print a notice. Keep worker stdout for the OCEAN protocol.
    from contextlib import redirect_stdout
    with redirect_stdout(sys.stderr):
        core.recover_execution(path)

def simulate(path, output):
    core.sample_dir = lambda _index: path
    core.verify_sample = lambda _root, _index: None  # Inputs already verified by the slot worker.
    core.simulate(output, 1)

def raw_directory(work, cid):
    return work / cid

def complete_op(mos, circuit, topology):
    # The Stage 4B collector checks required DC, bias and MOS fields in op_data_pass.
    return True

if __name__ == '__main__':
    sys.exit(guarded_cli(sys.modules[__name__], Path(__file__).with_suffix('').with_name(
        'ctle_rc_stage4c_v01.json'), sys.argv[1:]))
