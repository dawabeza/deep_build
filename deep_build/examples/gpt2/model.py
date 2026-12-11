from dataclasses import dataclass
from deep_build.nn.module import Module
from deep_build.nn.linear import Linear
from deep_build.nn.normalization import LayerNorm
from deep_build.nn.containers import Sequential
from deep_build.nn.embedding import Embedding
from deep_build.tensor import Tensor
from deep_build.nn.activations import GELU
from deep_build.nn.regularization import Dropout
from deep_build.autograd import no_grad
from transformers import AutoTokenizer, AutoModelForCausalLM
from deep_build.nn.helper_functions import multinomial
from deep_build.nn.helper_functions import top_k
import numpy as np
import torch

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
        self.resid_dropout= Dropout(0.1)
        self.attn_dropout = Dropout(0.1)
        
    def forward(self, x):
        B, T, C = x.shape()
        qkv = self.c_attn(x)
        q_pos, k_pos, v_pos = self.config.n_embed, 2 * self.config.n_embed, 3 * self.config.n_embed
        q, k, v = qkv[:, :, :q_pos], qkv[:, :, q_pos:k_pos], qkv[:, :, k_pos:v_pos]
        #splitting for multihead attention
        k = k.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)
        q = q.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)
        v = v.view((B, T, self.config.n_head, C // self.config.n_head)).transpose(1, 2)

        dk = self.config.n_embed // self.config.n_head

        #attn and attention mask
        attn_weight = q @ k.transpose(-1, -2) * (dk ** -0.5)
        attn_weight.data = np.where(self.mask[:T, :T] == 0, float("-inf"), attn_weight.data)
        attn_weight = attn_weight.softmax()

        #applying the dropout here
        attn_weight = self.attn_dropout(attn_weight)

        #merging the multihead attention part
        out = attn_weight @ v
        out = out.transpose(1, 2).contiguous().view((B, T, C))

        #project back to the residual stream
        out = self.c_proj(out)
        out = self.resid_dropout(out)
        self.out = out
        return self.out

class FeedForward(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.c_fc = Linear(config.n_embed, 4 * config.n_embed)
        self.c_proj = Linear(4 * config.n_embed, config.n_embed)
        self.resid_dropout = Dropout(0.1)
    
    def forward(self, x):
        x = Sequential([
            self.c_fc,
            GELU(),
            self.c_proj,
            self.resid_dropout
        ])(x)

        self.out = x
        return self.out

class Block(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.ln_1 = LayerNorm((config.n_embed,))
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm((config.n_embed,))
        self.mlp = FeedForward(config)
        
        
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
        self.ln_f = LayerNorm((config.n_embed,))
        self.embed_drop = Dropout(0.1)

    
    def forward(self, x):
        if x.ndim() != 2:
            raise ValueError("please provide a schema of (B, T)")
        B, T = x.shape()
        token_emb = self.wte(x)
        pos_emb = self.wpe(Tensor(np.arange(T)))
        x = token_emb + pos_emb
        #applying droput
        x = Sequential([
            self.embed_drop,
            self.h,
            self.ln_f
        ])(x)

        self.out = x
        return self.out

class GPT2LMHead(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = GPT2Model(config)
        self.lm_head = Linear(config.n_embed, config.vocab_size, bias=False)
        #weight tying!
        self.lm_head.weight = self.transformer.wte.weight
    
    @classmethod
    def from_pretrained(cls, config, model):
        print("model is importing right now")
        if model not in ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]:
            raise ValueError(f"unsupported model '{model}' ")
        from transformers import AutoModelForCausalLM
        imported_model = AutoModelForCausalLM.from_pretrained(model, low_cpu_mem_usage=True)
        imported_state = imported_model.state_dict()

        my_model = cls(config)
        my_state = my_model.state_dict()

        transponsed = ["attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight"]

        for key in imported_state.keys():
            with no_grad():
                if any(key.endswith(t) for t in transponsed):
                    my_state[key][:] = imported_state[key].T.numpy()
                else:
                    my_state[key][:] = imported_state[key].numpy()

        return my_model

    
    def forward(self, x):

        x = self.transformer(x)
        logits = self.lm_head(x)

        self.out = logits
        return self.out
    
    def generate(self, prompt="hi how are you", model="gpt2", k=50, temperature=1.0, max_tokens=10):
        tokenizer = AutoTokenizer.from_pretrained(model)
        tokens = tokenizer.encode(prompt)
        tokens = Tensor(np.expand_dims(np.array(tokens), 0))



        with no_grad():
            for _ in range(max_tokens):
                logits = self.forward(tokens)
                #applying temperature here
                logits = logits / temperature
                #selecting top_k indices
                torch_logits = torch.tensor(logits.data)
                torch_top_logits, torch_top_indices = torch.topk(torch_logits, 50)
                top_logits, top_indices = top_k(logits.data, k, dim=-1)
                top_k_probs = Tensor(top_logits).softmax()
                target_probs = top_k_probs[:, -1, :]
                next_top = multinomial(target_probs.data, 1)
                next_token = np.take_along_axis(top_indices[:, -1, :], next_top)
                tokens.data = np.concat((tokens.data, next_token), axis=1)
        return tokens


            


                







