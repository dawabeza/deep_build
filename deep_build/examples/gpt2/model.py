from dataclasses import dataclass
from deep_build.nn.module import Module
from deep_build.nn.linear import Linear
from deep_build.nn.normalization import LayerNorm
from deep_build.nn.containers import ModuleList, Sequential
from deep_build.nn.embedding import Embedding
from deep_build.tensor import Tensor
from deep_build.nn.activations import GELU

import numpy as np

@dataclass
class GPT2Config:
    n_layer: int = 12
    n_head: int = 12
    n_embed: int = 768
    vocab_size: int = 50257
    block_size: int = 1024

class CausalSelfAttention(Module):
    def __init__(self, config):
        assert config.n_embed % config.n_head == 0, "number of embedding must be divisible by the number of heads"
        super().__init__()
        self.config = config
        self.c_attn = Linear(config.n_embed, 3 * config.n_embed)
        self.c_proj = Linear(config.n_embed, config.n_embed)
        self.mask = np.tril(np.ones((config.block_size, config.block_size)))
        
    def forward(self, x):
        B, T, C = x.shape()
        kqv = self.c_attn(x)
        k_pos, q_pos, v_pos = self.config.n_embed, 2 * self.config.n_embed, 3 * self.config.n_embed
        k, q, v = kqv[:, :, :k_pos], kqv[:, :, k_pos:q_pos], kqv[:, :, q_pos:v_pos]
        #splitting for multihead attention
        k = k.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)
        q = q.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)
        v = v.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)

        #attn and attention mask
        attn_weight = q @ k.transpose(-1, -2)
        attn_weight.data = np.where(self.mask[:T, :T] == 0, float("-inf"), attn_weight.data)
        attn_weight = attn_weight.softmax()

        #merging the multihead attention part
        out = attn_weight @ v
        out = out.transpose(1, 2).contiguous()
        out = out.view((B, T, -1))

        #project back to the residual stream
        out = self.c_proj(out)
        self.out = out
        return self.out

class FeedForward(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.c_fc = Linear(config.n_embed, 4 * config.n_embed)
        self.c_proj = Linear(4 * config.n_embed, config.n_embed)

    
    def forward(self, x):
        x = Sequential([
            self.c_fc,
            GELU(),
            self.c_proj
        ])()

        self.out = x
        return self.out

class Block(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attn = CausalSelfAttention(config)
        self.mlp = CausalSelfAttention(config)
        self.ln_1 = LayerNorm((config.n_embed,))
        self.ln_2 = LayerNorm((config.n_embed,))
    
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        self.out = x
        return self.out


class GPT2Model(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = Embedding(config.vocab_size, config.n_embed)
        self.wpe = Embedding(config.block_size, config.n_embed)
        self.h = Sequential([Block(config) for _ in range(config.n_layer)])

    
    def forward(self, x):
        if x.ndim() != 2:
            raise ValueError("please provide a schema of (B, T)")
        B, T = x.shape()
        token_emb = self.wte(x)
        pos_emb = self.wpe(Tensor(np.arange(T)))
        print("embedding works well")

        x = token_emb + pos_emb
        x = self.h(x)
        self.out = x
        return self.out

class GPT2LMHead(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = GPT2Model(config)
        self.ln_f = LayerNorm((config.n_embed,))
        self.lm_head = Linear(config.n_embed, config.vocab_size, bias=False)
        #weight tying!
        self.lm_head.weight = self.transformer.wte.weight

    def forward(self, x):
        print("forwarding just started")
        logits = Sequential([
            self.transformer,
            self.ln_f,
            self.lm_head
        ])(x)
        print("layer spits out the output")

        self.out = logits
        return self.out







