import numpy as np
import torch
import torch.nn as nn
from torch import no_grad
from torch.nn.init import zeros_, normal_

from config import ModelConfig, TrainingConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        assert config.n_embed % config.n_head == 0, "number of embedding must be divisible by the number of heads"
        super().__init__()
        self.config = config
        self.attn = nn.Linear(config.n_embed, 3 * config.n_embed)
        self.proj = nn.Linear(config.n_embed, config.n_embed)
        self.mask = torch.tril(torch.ones((config.block_size, config.block_size)))
        self.resid_dropout = nn.Dropout(config.dropout)
        self.attn_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.attn(x)
        q_pos, k_pos, v_pos = self.config.n_embed, 2 * self.config.n_embed, 3 * self.config.n_embed
        q, k, v = qkv[:, :, :q_pos], qkv[:, :, q_pos:k_pos], qkv[:, :, k_pos:v_pos]
        # splitting for multihead attention
        k = k.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)
        q = q.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)
        v = v.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)

        dk = self.config.n_embed // self.config.n_head

        # attn and attention mask
        attn_weight = q @ k.transpose(-1, -2) * (dk ** -0.5)
        attn_weight.data = torch.where(
            self.mask[:T, :T].to(x.device) == 0, float("-inf"), attn_weight.data
        )
        attn_weight = attn_weight.softmax(dim=-1)

        # applying the dropout here
        attn_weight = self.attn_dropout(attn_weight)

        # merging the multihead attention part
        out = attn_weight @ v
        out = out.transpose(1, 2).contiguous().view((B, T, C))

        # project back to the residual stream
        out = self.proj(out)
        out = self.resid_dropout(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.fc = nn.Linear(config.n_embed, 4 * config.n_embed)
        self.proj = nn.Linear(4 * config.n_embed, config.n_embed)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = nn.Sequential(
            self.fc,
            nn.GELU(),
            self.proj,
            self.resid_dropout,
        )(x)

        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.ln_1 = nn.LayerNorm((config.n_embed,), config.layer_norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm((config.n_embed,), config.layer_norm_eps)
        self.mlp = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPTModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embed)
        self.wpe = nn.Embedding(config.block_size, config.n_embed)
        self.h = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm((config.n_embed,), config.layer_norm_eps)
        self.embed_drop = nn.Dropout(config.dropout)

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError("please provide a schema of (B, T)")
        B, T = x.shape
        token_emb = self.wte(x)
        pos_emb = self.wpe(torch.arange(T, device=x.device))
        x = token_emb + pos_emb
        # applying dropout
        x = nn.Sequential(
            self.embed_drop,
            self.h,
            self.ln_f,
        )(x)

        return x


class GPTLMHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = GPTModel(config)
        self.lm_head = nn.Linear(config.n_embed, config.vocab_size, bias=False)
        # model unconfidentialization

        self._init_transformer()
        with no_grad():
            self.lm_head.weight.data *= 0.01

    def _init_transformer(self, std=0.02):
        residual_std = std / np.sqrt(2 * self.config.n_layer)

        for name, module in self.named_modules():

            if isinstance(module, nn.Linear):
                weight_std = std

                if name.endswith(
                    ("attn.proj", "mlp.proj")
                ):
                    weight_std = residual_std

                normal_(module.weight, mean=0.0, std=weight_std)

                if module.bias is not None:
                    zeros_(module.bias)

            elif isinstance(module, nn.Embedding):
                normal_(module.weight, mean=0.0, std=std)

    def forward(self, x):
        x = self.transformer(x)
        logits = self.lm_head(x)

        return logits

    def generate(self, tokens, k=50, temperature=1.0, max_tokens=10):
        device = self.lm_head.weight.device
        tokens = torch.tensor(np.expand_dims(np.array(tokens), 0), dtype=torch.long, device=device)
        with no_grad():
            for _ in range(max_tokens):
                logits = self.forward(tokens)
                # applying temperature here
                logits = logits / temperature
                # selecting top_k indices
                torch_top_logits, torch_top_indices = torch.topk(logits, 50)
                top_logits, top_indices = torch.topk(logits, k, dim=-1)
                top_k_probs = top_logits.softmax(dim=-1)
                target_probs = top_k_probs[:, -1, :]
                next_top = torch.multinomial(target_probs, 1)
                next_token = torch.gather(top_indices[:, -1, :], -1, next_top)
                tokens = torch.cat((tokens, next_token), dim=1)
        return tokens