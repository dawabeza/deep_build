
from dataclasses import dataclass



@dataclass
class ModelConfig:
    # Vocabulary and sequence
    vocab_size: int = 8000
    block_size: int = 256

    # Transformer architecture
    n_layer: int = 6
    n_head: int = 8
    n_embed: int = 256

    # Regularization
    dropout: float = 0.1

    # Normalization
    layer_norm_eps: float = 1e-5

    def __post_init__(self):
        assert self.n_embed % self.n_head == 0
        assert self.vocab_size > 0
        assert self.block_size > 0


@dataclass
class TrainingConfig:
    # Batch settings
    batch_size: int = 4
    max_iters: int = 20_000

    # Evaluation
    eval_interval: int = 300
    eval_iters: int = 100
    log_interval: int = 1
    sample_tokens_len : int = 50

    # Optimizer
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1

    # Reproducibility
    seed: int = 42
    
    # DataLoader
    shuffle: bool = True
    drop_last: bool = True
