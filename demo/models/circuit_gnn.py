import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool

from utils.encoders import EdgeEncoder


class CircuitGNN(MessagePassing):
    def __init__(self, hidden_dim, out_dim, param_templates, str_params_templates, num_layers=4):
        super(CircuitGNN, self).__init__(aggr='add')

        # 把电路图中原始的节点信息和器件信息，分别转换成GNN能够处理的特征向量。
        # edge encoder里包括了 type no, source number, 元件参数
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
        # x就是node编号
        # 可以说data.batch 就是创建了一个一维数组； 这个数组长度是目前batch里的所有电路的所有node； 至于区分，则按顺序用数字
        # data.batch = torch.tensor([
        #     0, 0, 0,  # 电路 A 的 3 个 Node
        #     1, 1,  # 电路 B 的 2 个 Node
        #     2, 2, 2, 2  # 电路 C 的 4 个 Node
        # ])
        x, edge_index, edge_features, batch = data.x, data.edge_index, data.edge_features, data.batch

        # edge_attr = self.edge_encoder(edge_features)  # [num_edges, hidden_dim]
        # 判断 edge_features 是否是嵌套的 List， 如果是，就展开
        if isinstance(edge_features, list) and isinstance(edge_features[0], list):
            edge_features = [ef for sublist in edge_features for ef in sublist]

        # 之前已经将edge feature展平了， 这里送进去， 应该会出来 [ # of edge, 256 ]
        edge_attr = self.edge_encoder(edge_features)
        # x: [  # of node, 256]
        x = self.node_encoder(x)  # [num_nodes, hidden_dim]



        # 为什么做4次， 因为每次更新后node就会带上新的信息； 那在此学习也能学到他们了，就是相邻的信息
        for lin_msg, lin_upd in self.gnn_layers:
            # 每个 Node 从与它相连的邻居 Node 接收信息，并将这些信息聚合起来
            # 每个样本，哪怕电路一样， 参数不一样，也会导致node信息不一样
            # 所以shaper = ( # of nodes in different sample in batch , 256)
            m = self.propagate(edge_index, x=x, edge_attr=edge_attr)
            # 最终得到的 x 已经不仅是 Node 编号的映射，而是一个融合了电路拓扑结构与器件参数信息的节点表示
            x = F.relu(lin_upd(m) + x)


        # 我们需要把 Node-level Features 转换为 Graph-level Features。
        # 将所属同一个sample的node对应的行的256维向量相加再平均
        # 所以shape = [ number of different samples in batch , 256]
        graph_repr = global_mean_pool(x, batch)  # [batch_size, hidden_dim]
        # 最后输出 [different sample, performance]
        return self.output_mlp(graph_repr)

        # 因为我们的encoder， 所有edge的联系关系我们可以表达成一个256维的向量； 我们的node
        # encoder是把node映射倒一个256维的向量
        # 由于message是相加， 所以最后形状不变，一个node收到的messgae还是一个256维的向量
        # 最后我们的m的行数就是  # of node
    def message(self, x_j, edge_attr):
        # weight = self.edge_weight_mlp(edge_attr)  # outputs [num_edges, 1]
        # return weight * x_j + edge_attr
        return x_j + edge_attr
