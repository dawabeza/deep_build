from deep_build.nn.module import Module
from deep_build.nn.parameter import Parameter
import numpy as np

class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(np.random.randn(num_embeddings, embedding_dim))
    
    def forward(self, x):
        self.out = self.weight[x]
        return self.out