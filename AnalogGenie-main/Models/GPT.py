import torch
import torch.nn as nn
from torch.nn import functional as F

class Head(nn.Module):
    def __init__(self, head_size, n_embd, block_size, dropout):
        super().__init__()
        # Q（Query）	当前 Token 的查询特征	我需要什么信息？
        # K（Key）	Token 的匹配特征	我能够匹配什么样的查询？
        # V（Value）	Token 可以传递的信息	我能够提供什么信息？
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x)   
        q = self.query(x)
        # Scaled Dot-Product, 得到各个batch的weight
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5
        # 做一下mask， 因为我们希望它根据当前值去预测下一个值
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) 
        wei = F.softmax(wei, dim=-1)   # 被屏蔽的位置会在 Softmax 前被设置为负无穷
        wei = self.dropout(wei)
        v = self.value(x) 
        out = wei @ v 
        return out # (64, 1024, 64)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, block_size, dropout):
        super().__init__()
        # 创建了6个独立的 Attention Head。
        # 6个 Attention Head 并不是分别接收原始384维向量中的64维，而是每个 Head 都接收完整的384维向量，再通过自己的 Linear Layer 映射到64维
        self.heads = nn.ModuleList([Head(head_size, n_embd, block_size, dropout) for _ in range(num_heads)])

        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 每个head的shape (64, 1024, 64)
        # 6个head输出拼接  (64,1024,384)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # proj 是个384 -》384的映射， 为了更好的融合out特征向量
        # dropout是有一定概率把
        out = self.dropout(self.proj(out))
        return out

class FeedFoward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size, n_embd, block_size, dropout)
        self.ffwd = FeedFoward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        # FFN 负责的是信息加工与特征提取
        # 我们还需要进一步分析这些组合起来的信息，提取其中更复杂的特征。这就是 FFN 的作用
        x = x + self.ffwd(self.ln2(x))
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size, n_embd, block_size, n_head, n_layer, dropout):
        super().__init__()
        # n_embd = 384  用多少个数值描述每种积木
        # vocab_size代表着我们一共有多少个元件类型
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        # 创建一个包含6个 Block 对象的列表。
        # 后一层block的输入x已经已经包含了上下文的信息， 再加上每层的QKV相互独立， 能更加丰富的学习上下文
        # 增加层数的主要意义是提高信息处理的深度
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head, block_size=block_size, dropout=dropout) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.block_size = block_size
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        # idx is x,  target is y
        B, T = idx.shape    # (64, 1024)
        tok_emb = self.token_embedding_table(idx)
        # arange(T）  =    tensor([0, 1, 2, 3, ..., 1022, 1023])

        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))

        # 为什么要做pos_emb，假设说idx里有两个相同元件，没有pos我们就区分不出他们
        x = tok_emb + pos_emb
        # x.shape(64, 1024, 384)
        x = self.blocks(x)
        # 再归一化一下
        x = self.ln_f(x)
        # lm_head = nn.Linear(n_embd, vocab_size)
        # 就是给到不同位置上各个不同元件的得分
        logits = self.lm_head(x) 

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # view 将三维 Tensor 转换为二维 Tensor，把 Batch Dimension 和 Sequence Dimension 合并起来，方便后续计算 Cross Entropy Loss
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            # log_probs = F.log_softmax(logits, dim=-1)
            # loss = F.nll_loss(log_probs, targets)
            # Cross Entropy 会提取target提供索引对应的概率， 根据它计算loss， 概率越大， loss越小
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=0.7):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]  
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)  
            idx_next = torch.multinomial(probs, num_samples=1) 
            idx = torch.cat((idx, idx_next), dim=1)  
        
        return idx