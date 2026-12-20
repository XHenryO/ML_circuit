"""Stage 4C ctle_ind adapter for the unchanged Stage 4B circuit and extractors."""
import copy
import sys
from pathlib import Path

from stage4c_batch_support import compare_mapping, guarded_cli

import ctle_ind_stage4b as core

PREFIX = 'IND_4C'
CORE_DEPENDENCIES = ()
cadence_env = core.cadence_env
render = core.render
collect = core.collect
metrics = core.response_metrics
numeric = core.validation_update

def configure(config):
    core.set_config(config, core.HEADER)
    core.SPEC['headers']['validation'] += ',numeric_op_pass'

def prepare(source, config, topology, expected):
    configure(config)
    mapped = copy.deepcopy(topology)
    mapped['parameters'] = [sp for sp in mapped['parameters'] if sp['field'] != 'ind_h']
    lines, names, includes = core.prepare_netlist(source, mapped)
    mapped['parameters'] = copy.deepcopy(topology['parameters'])
    core.bind_inductance(mapped, names, topology, 'ind_h')
    compare_mapping(mapped, topology, includes, expected)
    return lines, names

def simulate(path, output):
    core.OUT = output
    core.checked = lambda _index: (path, None, None, path.parent.name)
    core.cp = lambda batch: output / '_checkpoints' / batch
    return core.simulate(1)

def raw_directory(work, cid):
    return work / cid

def complete_op(mos, circuit, topology):
    # The Stage 4B collector checks required DC, bias and MOS fields in op_data_pass.
    return True

def recover(path):
    # Stage 4B's simulator checks its process marker and archives interrupted runs.
    pass

if __name__ == '__main__':
    sys.exit(guarded_cli(sys.modules[__name__], Path(__file__).with_suffix('').with_name(
        'ctle_ind_stage4c_v01.json'), sys.argv[1:]))
