import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

from models.circuit_gnn import CircuitGNN
from utils.io_tools import load_yaml, seed_everything
from train.train_eval_gnn import train, evaluate
from utils.visual_utils import plot_loss_curves
from utils.model_utils import init_weights


seed_everything(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# device = torch.device("cpu")
print("torch.cuda.is_available()",torch.cuda.is_available())

dataset_dir = PROJECT_ROOT / "dataset"
checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_gnn_model.pt"
loss_plot_path = PROJECT_ROOT / "plots" / "gnn" / "GNNLoss.pdf"
data_config = load_yaml(PROJECT_ROOT / "config" / "data_config.yaml")
global_perf_list = list(data_config['Performance'].keys())
circuit_to_code = data_config['Classes']

batch_size = 256
num_epochs = 1000
patience = 7
lr = 1e-3
hidden_dim = 256

# Load dataset and wrap in DataLoader
gnn_data = torch.load(dataset_dir / "gnn_data.pt", weights_only=False)

train_data = gnn_data["train"]
val_data = gnn_data["val"]
# train_data = Subset(gnn_data["train"], range(5000))
# val_data = Subset(gnn_data["val"], range(100))
print(f"[INFO] {len(train_data)} train samples, {len(val_data)} validation samples.")

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

param_templates = load_yaml(dataset_dir / "param_templates.yaml")
str_params_templates = load_yaml(dataset_dir / "str_params_templates.yaml")

# ==== Model ====
model = CircuitGNN(
    hidden_dim=hidden_dim,
    out_dim=len(global_perf_list),
    param_templates=param_templates,
    str_params_templates=str_params_templates
).to(device)


# 只会初始化 CircuitGNN 中所有的 nn.linear 部分
model.apply(init_weights)

# pretrained_path = PROJECT_ROOT / "checkpoints" / "best_gnn_model_v4.pt"
# if pretrained_path:
#     print(f"[INFO] Loading pretrained weights from {pretrained_path}")
#     model.load_state_dict(torch.load(pretrained_path, map_location=device, weights_only=True))
# else:
#     model.apply(init_weights)

optimizer = torch.optim.Adam(model.parameters(), lr=lr)
# 当 GNN 的 Validation Loss 长时间没有改善时，自动降低学习率，让模型以更小的步长继续优化。
scheduler = ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
)

# ==== Training Loop ====
best_val_loss = float("inf")
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
# best_val_loss = evaluate(model, val_loader, device)
patience_counter = 0
train_losses = []
val_losses = []

for epoch in range(1, num_epochs + 1):
    print(f"\n🎯 Epoch {epoch}/{num_epochs}")

    train_loss = train(model, train_loader, optimizer, device)
    # loss is marked mse
    val_loss = evaluate(model, val_loader, device)
    scheduler.step(val_loss)

    print(f"  🟢 Train Loss: {train_loss:.4f}")
    print(f"  🔵 Val   Loss: {val_loss:.4f}")

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), checkpoint_path)
        print("  💾 Saved best model.")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("  ⏹️ Early stopping triggered.")
            break

loss_plot_path.parent.mkdir(parents=True, exist_ok=True)
plot_loss_curves(train_losses, val_losses, title="GNN Training Loss", save_path=loss_plot_path, log_scale=False)
