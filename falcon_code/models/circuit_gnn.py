import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool

from utils.encoders import EdgeEncoder


class CircuitGNN(MessagePassing):
    def __init__(self, hidden_dim, out_dim, param_templates, str_params_templates, num_layers=4):
        super(CircuitGNN, self).__init__(aggr='add')

        # 把电路图中原始的节点信息和器件信息，分别转换成GNN能够处理的特征向量。
        self.edge_encoder = EdgeEncoder(hidden_dim, param_templates, str_params_templates)
        self.node_encoder = nn.Linear(in_features=1, out_features=hidden_dim)

        # 创建一个专门用来存放神经网络层的容器
        self.gnn_layers = nn.ModuleList()
        for _ in range(num_layers):
            # 初始值num = 4, 每层定义了两个Linear，但不代表实际计算时两个都会执行
            self.gnn_layers.append(
                nn.ModuleList([
                    nn.Linear(hidden_dim, hidden_dim),     # 分别是输入和输出dimension
                    nn.Linear(hidden_dim, hidden_dim)
                ])
            )

        # self.edge_weight_mlp = nn.Sequential(
        #     nn.Linear(hidden_dim, hidden_dim // 2),
        #     nn.ReLU(),
        #     nn.Linear(hidden_dim // 2, 1),
        #     nn.Sigmoid()  # optional, to bound weights between 0 and 1
        # )

        # 这里是 FALCON 的 GNN 最后一个模块：Output MLP，
        # 它的作用是将 GNN 提取的电路图特征转换为 16 个 Performance Metrics 的预测值

        # nn.Sequential()是PyTorch提供的一个容器。
        # 它的作用是：把多个神经网络层按照定义顺序连接起来，输入依次经过这些层。
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),   # 进行标准化的同时，会有一个平移加缩放， 后两个是可学习的
            nn.ReLU(),                    # 激活函数，《=0：=0， 》0，不变
            nn.Linear(hidden_dim, out_dim)
        )
        # 最后的线性层的weight用normal distribution初始化
        nn.init.normal_(self.output_mlp[3].weight, mean=0.0, std=1e-3)
        # 最后的线性层的偏置向量， bias全设为0
        nn.init.zeros_(self.output_mlp[3].bias)

    def forward(self, data):
        x, edge_index, edge_features, batch = data.x, data.edge_index, data.edge_features, data.batch

        # edge_attr = self.edge_encoder(edge_features)  # [num_edges, hidden_dim]
        if isinstance(edge_features, list) and isinstance(edge_features[0], list):
            edge_features = [ef for sublist in edge_features for ef in sublist]

        edge_attr = self.edge_encoder(edge_features)
        x = self.node_encoder(x)  # [num_nodes, hidden_dim]

        for lin_msg, lin_upd in self.gnn_layers:
            m = self.propagate(edge_index, x=x, edge_attr=edge_attr)
            x = F.relu(lin_upd(m) + x)

        graph_repr = global_mean_pool(x, batch)  # [batch_size, hidden_dim]
        return self.output_mlp(graph_repr)

    def message(self, x_j, edge_attr):
        # weight = self.edge_weight_mlp(edge_attr)  # outputs [num_edges, 1]
        # return weight * x_j + edge_attr
        return x_j + edge_attr
