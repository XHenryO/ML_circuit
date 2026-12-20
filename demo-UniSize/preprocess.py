"""Read-only data preflight. No files are created in either source dataset."""

import argparse

from train.classifier import classifier
from train.inputs import Release
from utils.io_tools import ABC, settings

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ABC)
    data = Release(settings(parser.parse_args().config))
    classifier(data, "cpu")
    for t in data.blocks:
        block = data.topology(t)
        print(t, block.names, {k: len(ds) for k, ds in block.sets.items()})
