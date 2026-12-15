"""FALCON circuit_dataset adaptation. Keep topology templates and SI parameters in memory."""

import torch
from torch_geometric.data import Data, Dataset


def resolve_edge_features(edge_attr_list, x_params, param_names, param_templates):
    # Tensor indexing preserves gradients and shared symbols. No missing-value fallback.
    symbols = dict(zip(param_names, x_params.unbind(), strict=True))
    features = []
    for attr in edge_attr_list:
        component = attr["component"]
        fixed, variable = attr["numeric_attrs"], attr["parametric_attrs"]
        params = [
            symbols[variable[k]] if k in variable else x_params.new_tensor(fixed[k])
            for k in param_templates[component.split("_")[0]]
        ]
        features.append(
            dict(type=component, source_type=fixed.get("type", "none"), params=torch.stack(params))
        )
    return features


def regenerate_edge_features(data, new_x_params=None, scale_vector=None, param_templates=None):
    x = new_x_params if new_x_params is not None else data.x_params
    if scale_vector is not None:
        x = x * x.new_tensor(scale_vector)
    data.edge_features = resolve_edge_features(
        data.flat_edge_attrs, x, data.param_names, param_templates
    )
    data.x_params = x
    return data


class CircuitGraphDataset(Dataset):
    """One base dataset per split so train does not serialize the test targets."""

    def __init__(self, graphs, templates, params, rows, targets, test=False):
        super().__init__()
        self.param_templates = templates
        self.test = test
        self.graphs = {
            t: (
                torch.tensor(g["x"], dtype=torch.float32),
                torch.tensor(g["edge_index"], dtype=torch.long),
                list(g["edge_attr_dict"].values()),
            )
            for t, g in graphs.items()
        }
        # Compact local row numbers keep all other splits (including reserved data) out of PT.
        rows = rows.copy()
        self.params = {}
        for t, block in rows.groupby("topology"):
            names, values = params[t]
            self.params[t] = (names, values[block.merged_row.to_numpy()])
        rows["local_row"] = rows.groupby("topology").cumcount()
        self.records = list(
            rows[
                [
                    "uid",
                    "topology",
                    "label",
                    "local_row",
                    "numeric_op_pass",
                    "ac_valid",
                    "global_row",
                ]
            ].itertuples(index=False, name=None)
        )
        self.targets = targets

    def len(self):
        return len(self.records)

    def get(self, idx):
        uid, t, label, row, op, valid, global_row = self.records[idx]
        nodes, edges, attrs = self.graphs[t]
        names, values = self.params[t]
        y = self.targets[idx].reshape(1, -1)
        x = values[row].clone()
        data = Data(
            x=nodes.clone(),
            edge_index=edges.clone(),
            x_params=x,
            param_names=list(names),
            y_performance=y.clone(),
            performance_mask=torch.ones_like(y),
            circuit_type_code=label,
            circuit_type=t,
            sample_id=uid,
            global_row=global_row,
            numeric_op_pass=op,
            ac_valid=valid,
        )
        data.edge_features = resolve_edge_features(attrs, x, names, self.param_templates)
        if self.test:
            data.flat_edge_attrs = attrs
        return data
