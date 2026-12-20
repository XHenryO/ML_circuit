"""Projected Adam on independent, dimensionless CTLE coordinates."""

from copy import copy
from time import perf_counter

import numpy as np
import torch
from torch_geometric.data import Batch

from data_modules.circuit_dataset import regenerate_edge_features
from inverse.inputs import ensure
from utils.data_utils import scale


def array(tensor):
    return tensor.detach().cpu().numpy()


def predict(top, si):
    # Map the unmodified single-graph forward over independent starts.
    def one(point):
        graph = copy(top.graph)
        graph.batch = torch.zeros(len(graph.x), dtype=torch.long, device=point.device)
        regenerate_edge_features(graph, point.float(), param_templates=top.inputs.templates)
        return top.inputs.predict(graph)[0]

    return torch.vmap(one)(si)


class Search:
    def __init__(self, top, indices, target):
        self.top = top
        self.idx = indices
        ref = top.inputs.mean
        self.target = ref.new_tensor(target)
        self.initial = top.train_si[indices]
        self.box = np.array([top.domains[r.stage, r.sampling_group]
                             for r in top.train.iloc[indices].itertuples()])
        a, b = top.coordinates(self.box).transpose(1, 0, 2)
        self.offset = ref.new_tensor(a)
        self.span = ref.new_tensor(b - a)
        self.logs = torch.as_tensor(top.logs, device=ref.device)
        self.z0 = ref.new_tensor((top.coordinates(self.initial) - a) / np.where(b > a, b-a, 1))
        ensure(bool(((self.z0 >= -1e-9) & (self.z0 <= 1+1e-9)).all()), "Start outside domain")
        self.z0.clamp_(0, 1)
        radius = top.inputs.config["local_radius"]
        self.lo = (self.z0 - radius).clamp(min=0)
        self.hi = (self.z0 + radius).clamp(max=1)
        self.hi[self.span == 0] = 0

    def decode(self, z):
        raw = self.offset + z * self.span
        return torch.where(self.logs, raw.exp(), raw)

    def forward(self, z):
        db = predict(self.top, self.decode(z))
        loss = (db - self.target).square() @ self.top.inputs.weight_tensor
        return loss, db

    def run(self, steps):
        then = perf_counter()
        z = torch.nn.Parameter(self.z0.clone())
        optimizer = torch.optim.Adam([z], lr=self.top.inputs.config["learning_rate"])
        trace, gradients, predictions = [], [], []
        for iteration in range(steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss, db = self.forward(z)
            loss.sum().backward()
            trace.append(torch.cat([loss[:, None], z], dim=1).detach())
            gradients.append(z.grad.detach())
            predictions.append(db.detach())
            if iteration < steps:
                optimizer.step()
                with torch.no_grad():
                    z.clamp_(self.lo, self.hi)
        log = array(torch.stack(trace))
        grad = array(torch.stack(gradients))
        ensure(np.isfinite(log).all() and np.isfinite(grad).all()
               and (log[:, :, 1:] >= array(self.lo)).all()
               and (log[:, :, 1:] <= array(self.hi)).all(), "Invalid trajectory")
        self.best = log[:, :, 0].argmin(axis=0)
        rows = np.arange(len(self.idx))
        self.log, self.grad = log, grad
        self.continuous = array(self.decode(z.new_tensor(log[self.best, rows, 1:])))
        self.pred_initial = array(predictions[0])
        self.pred_cont = array(torch.stack(predictions))[self.best, rows]
        self.bounds = np.stack([array(self.decode(self.lo)), array(self.decode(self.hi))], axis=1)
        self.quantized = self.round_to_grid()
        self.pred = array(predict(self.top, z.new_tensor(self.quantized)))
        self.loss = (self.pred - array(self.target)) ** 2 @ self.top.inputs.weights
        ensure(np.isfinite(self.loss).all(), "Nonfinite quantized prediction")
        self.seconds = perf_counter() - then
        return self

    def round_to_grid(self):
        out = self.top.quantize(self.continuous)
        lower, upper = self.bounds.transpose(1, 0, 2)
        for j, step in enumerate(self.top.steps):
            if step:
                lo = np.ceil(lower[:, j] / step - 1e-8) * step
                hi = np.floor(upper[:, j] / step + 1e-8) * step
                out[:, j] = np.clip(out[:, j], lo, hi)
            else:
                out[:, j] = [float(format(x, ".15g")) for x in out[:, j]]
        ensure(np.allclose(out, self.top.quantize(out), rtol=1e-11, atol=0)
               and np.all(out >= lower * (1-1e-11)) and np.all(out <= upper * (1+1e-11)),
               "Quantization violates local domain")
        return out


def audit(top, excluded):
    inputs = top.inputs
    pos = int(top.val[~top.val.uid.isin(excluded)].iloc[0].position)
    original = inputs.val[pos]
    graph = Batch.from_data_list([original]).to(inputs.device)
    raw = inputs.model(graph)
    db = raw * inputs.scale + inputs.mean
    scaler_error = abs(array(db) - scale(array(raw), inputs.scalers, inverse=True)).max()
    replay_error = abs(array(db)[0] - inputs.archived_pred[pos]).max()
    replay_graph = abs(array(predict(top, graph.x_params.reshape(1, -1))) - array(db)).max()
    ensure(scaler_error < 1e-10 and max(replay_error, replay_graph) < 1e-3, "Validation replay")
    # Verify each symbolic slot, including repeat edges and constants.
    counts = dict.fromkeys(top.names, 0)
    point = inputs.mean.new_tensor(top.train_si[0]).float().requires_grad_()
    updated = regenerate_edge_features(copy(top.graph), point, param_templates=inputs.templates)
    for attr, edge in zip(top.graph.flat_edge_attrs, updated.edge_features, strict=True):
        for field, value in zip(inputs.templates[edge["type"].split("_")[0]], edge["params"], strict=True):
            symbol = attr["parametric_attrs"].get(field)
            if symbol:
                j = top.names.index(symbol)
                expected = torch.zeros_like(point)
                expected[j] = 1
                actual = torch.autograd.grad(value, point, retain_graph=True)[0]
                ensure(torch.equal(actual, expected) and value == point[j], symbol)
                counts[symbol] += 1
            else:
                ensure(value == point.new_tensor(attr["numeric_attrs"][field]), "Fixed device")
    ensure(min(counts.values()) > 0, "Unbound symbol")
    ids = top.train.index[top.train.sampling_group.eq("global_lhs")][:3].tolist()
    trial = Search(top, ids, inputs.archived_true[pos])
    z = trial.z0.clone().requires_grad_()
    loss, initial = trial.forward(z)
    loss.sum().backward()
    ensure(torch.isfinite(z.grad).all(), "Nonfinite parameter gradients")
    interior = (z > 0.001) & (z < 0.999)
    row, col = np.unravel_index(array(z.grad.abs() * interior).argmax(), z.shape)
    delta = torch.zeros_like(z)
    delta[row, col] = 0.0002
    plus, changed = trial.forward(z + delta)
    minus, _ = trial.forward(z - delta)
    fd = float(((plus[row] - minus[row]) / 0.0004).item())
    auto = float(z.grad[row, col].item())
    rel = abs(fd-auto) / max(abs(auto), 1e-10)
    ensure(rel < 0.08 and (initial - changed).abs().max() > 0, f"{top.name} FD {fd} vs {auto}")
    trial.run(12)
    ensure((trial.loss < trial.log[0, :, 0]).any(), "Pilot optimization failed")
    probes = {}
    for j in np.flatnonzero(np.abs(trial.grad).max((0, 1)) == 0):
        values = inputs.mean.new_tensor(top.train_si[:32])
        outputs, embeddings = [], []
        for endpoint in (top.train_si[:, j].min(), top.train_si[:, j].max()):
            values[:, j] = float(endpoint)
            outputs.append(array(predict(top, values)))
            graph = regenerate_edge_features(copy(top.graph), values[0].float(),
                                             param_templates=inputs.templates)
            embeddings.append(array(inputs.model.edge_encoder(graph.edge_features)))
        probes[top.names[j]] = dict(max_db=float(abs(outputs[0]-outputs[1]).max()),
                                    max_encoded_change=float(abs(embeddings[0]-embeddings[1]).max()))
    inputs.unchanged()
    return dict(topology=top.name, validation_uid=original.sample_id, scaler_max_db=float(scaler_error),
                replay_max_db=float(replay_error), template_max_db=float(replay_graph),
                edge_bindings=counts, zero_gradient_probes=probes,
                finite_difference=fd, autograd=auto, relative_difference=rel,
                variable=top.names[col], initial_loss=trial.log[0,:,0].tolist(),
                quantized_loss=trial.loss.tolist(), pilot_grad_max=np.abs(trial.grad).max((0,1)).tolist(),
                output_delta_db=float((initial-changed).abs().max().item()), state_unchanged=True)

