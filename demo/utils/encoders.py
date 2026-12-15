import torch
import torch.nn as nn
import torch.nn.functional as F

# ELEMENT_TYPES = [
#     "nmos", "pmos", "resistor", "capacitor", "vsource",
#     "port", "inductor", "balun", "isource"
# ]
ELEMENT_TYPES = [
    "nmos_DG", "nmos_GS", "nmos_DS",
    "pmos_DG", "pmos_GS", "pmos_DS",
    "balun_D1", "balun_D2",
    "resistor", "capacitor", "inductor",
    "vsource", "isource", "port"
]

SCALE_FACTORS = {
    'capacitor': {'c': 1e-12},
    'resistor': {'r': 1e3},
    'inductor': {'l': 1e-9},
    'nmos': {'m': 1.0, 'w': 1e-6, 'l': 1e-9, 'nf': 1.0},
    'pmos': {'m': 1.0, 'w': 1e-6},
    'vsource': {'dc': 1.0, 'mag': 1.0, 'phase': 1.0},
    'isource': {'dc': 1e-3, 'mag': 1e-3},
    'port': {'dbm': 1.0, 'dc': 1.0, 'freq': 1e9, 'num': 1.0},
    'balun': {'rout': 1.0}
}

element_to_idx = {t: i for i, t in enumerate(ELEMENT_TYPES)}

class EdgeEncoder(nn.Module):
    def __init__(self, out_dim, param_templates, str_params_templates):
        super().__init__()

        # source_to_idx 相当于这个
        # source_to_idx = {
        #     "dc": 0,
        #     "none": 1,
        #     "sine": 2
        # }
        # REGION_TYPES = list(str_params_templates['region'].keys())
        SOURCE_TYPES = list(str_params_templates['source_type'].keys())
        # self.region_to_idx = {r: i for i, r in enumerate(REGION_TYPES)}
        self.source_to_idx = {s: i for i, s in enumerate(SOURCE_TYPES)}

        # 相当于 nn.Embedding(14， 256)
        # 把 type_id 映射成 一个 256维的向量（可训练）
        self.type_embed = nn.Embedding(len(ELEMENT_TYPES), out_dim)
        # self.region_embed = nn.Embedding(len(REGION_TYPES), out_dim)


        self.source_embed = nn.Embedding(len(SOURCE_TYPES), out_dim)

        # ModuleDict是一个储存神经网络的字典
        # Create one MLP per element type(也就是电阻，电容那些)
        # 但是如 nmos 含有两个参数，len(param_templates[t] = 2

        # linear 它的input dimension 要求的是输入数据的最后一维数据等于他
        self.param_mlps = nn.ModuleDict({
            t: nn.Sequential(
                nn.Linear(len(param_templates[t]), out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim)
            ) for t in param_templates
        })

        self.final = nn.Sequential(
            nn.Linear(3 * out_dim, out_dim),
            nn.ReLU(),
        )

        self.param_templates = param_templates

    def forward(self, edge_features):
        # edge_features = [
        #     {
        #         "type": "nmos_DG",
        #         "source_type": "none",
        #         "params": torch.tensor([2.0, 10e-6])
        #     },
        #     {
        #         "type": "resistor",
        #         "source_type": "none",
        #         "params": torch.tensor([1000.0])
        #     }
        # ]

        # ===== 设备修正：嵌入表的索引必须和对应的权重位于同一设备 =====
        # ***************************************************************************************************************************************************************************
        # 原代码在 forward 内新建 CPU 索引。此时 batch.to(device) 已执行，
        # 因此 GPU 训练时，下面两张嵌入表在 GPU 上，原索引却留在 CPU 上。
        # type_ids = torch.tensor([element_to_idx.get(e['type'], 0) for e in edge_features], device='cpu')
        # region_ids = torch.tensor([self.region_to_idx.get(e['region'], 0) if e['region'] else 0 for e in edge_features], device='cpu')
        # source_ids = torch.tensor([self.source_to_idx.get(e['source_type'], 0) if e['source_type'] else 0 for e in edge_features], device='cpu')

        # 新代码：直接在各自嵌入表所在的设备上创建整数索引，CPU 和 GPU 均适用。
        type_ids = torch.tensor(
            [element_to_idx.get(e['type'], 0) for e in edge_features],
            dtype=torch.long, device=self.type_embed.weight.device,
        )
        source_ids = torch.tensor(
            [self.source_to_idx.get(e['source_type'], 0) if e['source_type'] else 0 for e in edge_features],
            dtype=torch.long, device=self.source_embed.weight.device,
        )

        # 我们在初始化的时候已经有了一个对应14个id映射完的14个256维向量，这里是取出对应的那个向量
        type_emb = self.type_embed(type_ids)
        # region_emb = self.region_embed(region_ids)
        # 同上
        source_emb = self.source_embed(source_ids)

        param_vecs = []
        for e in edge_features:
            # raise ValueError(e)
            # t = e['type']
            comp_type = e['type']           # e.g., 'nmos_DG'
            base_type = comp_type.split("_")[0]     # 取nmos
            params = e['params']  # already a tensor

            param_names = self.param_templates[base_type]

            # 缩放因子， 缩放是为了gnn在训练的时候各input尺寸差不多
            scale_dict = SCALE_FACTORS.get(base_type, {})

            # 执行缩放
            scaled_values = [
                params[i] / scale_dict.get(param_names[i], 1.0) for i in range(len(param_names))
            ]


            # scaled_tensor = torch.tensor(scaled_values, dtype=torch.float32).to(params.device)
            # 把这里的list转换为tensor
            scaled_tensor = torch.stack(scaled_values)

            # 取出这个元件专属的mlp
            mlp = self.param_mlps[base_type]
            # unsqueeze(0) 会增加一个维度
            # output = mlp(scaled_tensor.unsqueeze(0))
            # 然后 append(output)  output: [1,256]
            param_vecs.append(mlp(scaled_tensor.unsqueeze(0)))

        # 将多个[1,256]拼接成 [n, 256]
        param_vecs = torch.cat(param_vecs, dim=0)  # [num_edges, out_dim]

        # 将三种属性按列拼接  因为三种属性分别都是[n,256]
        # 拼接完后变成 [n,768]
        # 默认情况下，以下三个的模型 使用标准正态分布初始化
        concat = torch.cat([type_emb, source_emb, param_vecs], dim=-1)

        # if len(edge_features) > 0:
        #     # Debug print for the first edge
        #     e = edge_features[0]
        #     t = e['type']
        #     region = e.get('region', 'none')
        #     source = e.get('source_type', 'none')
        #     params = e['params']

        #     base_type = t.split("_")[0]
        #     print("\n🔍 [Edge Debug]")
        #     print(f"\nType:         {t}")
        #     print(f"\nRegion:       {region}")
        #     print(f"\nSource Type:  {source}")
        #     print(f"\nBase Type:    {base_type}")
        #     print(f"\nParams:       {params.tolist()}")
        #     print(f"\nParam MLP:    {self.param_mlps[base_type](params.unsqueeze(0)).detach().cpu().numpy().flatten().tolist()}")
        #     print(f"\nType Embed:   {type_emb[0]}")
        #     print(f"\nRegion Embed: {region_emb[0]}")
        #     print(f"\nSource Embed: {source_emb[0]}")

        return self.final(concat)

