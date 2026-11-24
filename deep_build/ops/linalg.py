from deep_build.tensor import Tensor
from deep_build.graph import build_graph
import numpy as np

class MatMul:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)

        self.children = [self.a, self.b]
    
    def forward(self):
        data = np.dot(self.a.data, self.b.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(self.out.grad.data @ self.b.data.T)
        if self.b.requires_grad:
            self.b.accumulate_grad(self.a.data.T @ self.out.grad.data)
    
    def __repr__(self):
        return f"MatMul"
