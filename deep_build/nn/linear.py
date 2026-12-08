from deep_build.tensor import Tensor
from deep_build.nn.module import Module
from deep_build.nn.parameter import Parameter
import numpy as np

class Linear(Module):
    def __init__(self, in_features, out_features,  bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(np.random.randn(out_features, in_features))
        self.bias = Parameter(np.random.randn(out_features)) if bias else None
    
    def forward(self, x):
        self.out = x @ self.weight.t()
        if self.bias is not None:
            self.out += self.bias
        return self.out
    
    def __repr__(self):
        return f"Linear(in_features={self.in_features}, out_features={self.out_features})"
    
    
    