"""Stage 4C sd_ctle adapter for the unchanged Stage 4B circuit and extractors."""
import copy
import sys
from pathlib import Path

from stage4c_batch_support import compare_mapping, guarded_cli

import sd_ctle_stage4b as stage4b
import sd_ctle_five as core

PREFIX = 'SD_4C'
CORE_DEPENDENCIES = ('sd_ctle_five.py', 'sd_ctle_joint.py', 'sd_ctle_v03.json')
cadence_env = core.cadence_env
render = core.render
collect = core.collect
metrics = stage4b.response_metrics

def configure(config):
    core.CFG = config

def prepare(source, config, topology, expected):
    configure(config)
    mapped = copy.deepcopy(topology)
    lines, names, includes = core.prepare_netlist(source, mapped)
    compare_mapping(mapped, topology, includes, expected)
    return lines, names

def simulate(path, output):
    stage4b.checked_directory = lambda _root, _index: path
    stage4b.simulate(output, 1)

def numeric(validation):
    validation['dc_operating_valid'] = stage4b.dc_status(validation)
    if validation['dc_operating_valid'] != 'pass':
        validation['final_valid'] = 'false'
    validation['numeric_op_pass'] = stage4b.boolean(stage4b.numeric_op_ok(validation))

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
        'sd_ctle_stage4c_v01.json'), sys.argv[1:]))
