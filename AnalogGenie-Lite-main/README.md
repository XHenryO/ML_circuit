# AnalogGenie-Lite

**Multi-level graph compression for efficient analog circuit topology generation.**

> **Paper:** AnalogGenie-Lite (ICML 2025)

This repository provides the compression pipeline that plugs into the [AnalogGenie](https://github.com/xz-group/AnalogGenie) framework. It converts SPICE netlists into compact token sequences through three stages of compression, enabling more efficient generative model training.

---

## Pipeline

```
SPICE Netlist → [Graph-Level] → [Subgraph-Level] → [Sequence-Level] → Token Sequence
```

### Stage 1: Graph-Level Compression (`SPICE2GRAPH_compress.py`)

Parses SPICE netlists and port definitions into device-pin adjacency matrices, eliminating intermediate net names and establishing direct pin-to-pin connectivity. Each device is decomposed into pin nodes (e.g., `PM1_D`, `PM1_G`, `PM1_S`, `PM1_B`) connected in an intra-device cycle, with inter-device edges derived from shared nets.

### Stage 2: Subgraph-Level Compression (`graphcompress*.py`)

Identifies recurring subcircuit motifs via constrained subgraph isomorphism and collapses them into compact supernodes. Applied iteratively across multiple stages, where each stage targets a different motif pattern.

> **Note:** The target subgraph patterns in the provided scripts are hardcoded for our dataset. To use subgraph-level compression on your own circuits, you will need to mine frequent subgraphs from your dataset (e.g., using gSpan or similar frequent subgraph mining tools) and replace the hardcoded `target_graph_data`, `isolated_vertices`, and `non_isolated_lookup` definitions accordingly.

### Stage 3: Sequence-Level Compression (`Traverse_chinese.py`)

Linearizes the compressed graph into a token sequence by solving the Chinese Postman Problem — finding a minimum-cost Eulerian traversal that covers every edge with minimal repetition. Shorter sequences lead to more efficient training and inference.


