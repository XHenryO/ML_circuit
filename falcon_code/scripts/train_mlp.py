import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from torch_geometric.loader import DataLoader
from collections import Counter
import numpy as np
import torch
from copy import deepcopy

from models.mlp_classifier import MLPClassifier
from train.train_eval_mlp import train, evaluate
from utils.io_tools import load_yaml, seed_everything
from utils.visual_utils import plot_loss_curves

# 用于控制终端显示的文字颜色
YELLOW = "\033[93m"
RESET = "\033[0m"
seed_everything(42)

# -------------------------------
# Config
# -------------------------------
data_config = load_yaml(PROJECT_ROOT / "config" / "data_config.yaml")
global_perf_list = list(data_config['Performance'].keys())
circuit_to_code = data_config['Classes']

dataset_path = PROJECT_ROOT / "dataset" / "performance_class_data.pt"
checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_mlp_model.pt"
loss_plot_path = PROJECT_ROOT / "plots" / "mlp" / "MLPLoss.pdf"
# batch size代表模型在每个epoch内一次拿多少样本训练,更新参数
# 一个 Batch 内的 256 个样本使用同一组模型参数进行计算，直到这个 Batch 的 Loss 和梯度计算完成，才统一更新一次参数
batch_size = 256
# 每个隐藏层有256个神经元
hidden_dim = 256
# 下一个epoch继承上一次epoch训练后的数据
epochs = 200
lr = 0.0001

# -------------------------------
# Load Splitted Dataset
# -------------------------------
print("[INFO] Loading Splitted dataset...")

data = torch.load(dataset_path, weights_only=True)
train_dataset = data["train"]
val_dataset = data["val"]
test_dataset = data["test"]
print("[INFO] Loaded cached dataset.")

# DataLoaders
# 只针对train data, 每次遍历dataloader的时候,我们会打乱训练数据,也就是每次各个batch里的数据不一样
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

train_labels = [y for _, y in train_dataset]
val_labels = [y for _, y in val_dataset]
test_labels = [y for _, y in test_dataset]
# counter是一个计数工具,给出Counter({0: 3, 1: 2, 2: 1});
# .item则是把值提取出来变成类似 (类别编号, 样本数量)的键值配对, sorted排序; dict则是把他变成字典
print(f"{YELLOW}[DEBUG] Train class distribution:", dict(sorted(Counter(train_labels).items())), f"{RESET}")
print(f"{YELLOW}[DEBUG] Val class distribution:", dict(sorted(Counter(val_labels).items())), f"{RESET}")
print(f"{YELLOW}[DEBUG] Test class distribution:", dict(sorted(Counter(test_labels).items())), f"{RESET}")

# -------------------------------
# Model Setup
# -------------------------------
print("[INFO] Creating model...")
# cuda是显卡， cpu是处理器
print("torch.cuda.is_available()",torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_dim = len(global_perf_list)
output_dim = len(circuit_to_code)

# to(device)将模型的参数和相关张量移动到指定计算设备。
model = MLPClassifier(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

# -------------------------------
# Training Loop
# -------------------------------
print("[INFO] Starting training...")

# deepcopy创建一个完全独立的新对象，并复制原对象内部的数据； 这里model是个对线，所以直接赋值是不可以的
best_model = deepcopy(model)
best_loss = np.inf
train_losses = []
val_losses = []

for epoch in range(epochs):
    print(f"\n[INFO] Epoch {epoch+1}/{epochs}")
    train_loss = train(model, train_loader, optimizer, device)
    # return avg_loss and acc
    val_loss, _ = evaluate(model, val_loader, device, val=True)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_loss:
        best_model = deepcopy(model)
        best_loss = val_loss

checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
torch.save(best_model.state_dict(), checkpoint_path)
print("💾 Saved best model.")
loss_plot_path.parent.mkdir(parents=True, exist_ok=True)
plot_loss_curves(train_losses, val_losses, title="MLP Training Loss", save_path=loss_plot_path, log_scale=False)

test_loss, test_acc, test_preds, test_labels = evaluate(best_model, test_loader, device, return_preds=True)
print(f"[RESULT] Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}")
