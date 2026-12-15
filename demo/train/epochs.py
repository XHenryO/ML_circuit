"""Adapted from FALCON train/train_eval_mlp.py and train/train_eval_gnn.py."""

import torch
import torch.nn.functional as F
from prepare_dataset import require
from utils.data_utils import masked_mse_loss


def run_epoch(kind, model, loader, device, optimizer=None, collect=False):
    training = optimizer is not None
    model.train(training)
    total = count = correct = examples = 0
    outputs, targets, uids = [], [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            if training:
                optimizer.zero_grad()
            if kind == "mlp":
                x, y = (a.to(device) for a in batch)
                out = model(x)
                loss = F.cross_entropy(out, y)
                correct += int((out.argmax(1) == y).sum())
                examples += len(y)
                weight = 1  # FALCON averages batch cross-entropies for selection.
            else:
                batch = batch.to(device)
                out = model(batch)
                y, mask = batch.y_normalized, batch.performance_mask
                require(
                    out.shape == y.shape == mask.shape and torch.all(mask == 1),
                    "Step 3 expects a complete AC response for each graph",
                )
                loss = masked_mse_loss(out, y, mask)
                weight = int(mask.sum())
                if collect:
                    uids.extend(batch.sample_id)
            require(torch.isfinite(loss), "nonfinite loss")
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * weight
            count += weight
            if collect:
                outputs.append(out.detach().cpu())
                targets.append(y.detach().cpu())
    scores = {"loss": total / count}
    if kind == "mlp":
        scores["accuracy"] = correct / examples
    else:
        scores["normalized_mse"] = scores["loss"]
    if collect:
        return scores, torch.cat(outputs), torch.cat(targets), uids
    return scores
