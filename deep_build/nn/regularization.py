from deep_build.tensor import Tensor
import numpy as np
from deep_build.nn.module import Module

class Dropout(Module):
    def __init__(self, p: float = 0.5):
        super().__init__()
        if p < 0 or p >= 1:
            raise ValueError("Dropout probability must be in [0, 1)")
        self.p = p


    
    def forward(self, x: Tensor):
        if not self.training:
            return x
        self.mask = np.random.binomial(1, 1 - self.p, size=x.shape()) / (1 - self.p)
        self.out = x * Tensor(self.mask)
        return self.out

