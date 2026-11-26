from deep_build.tensor import Tensor
from deep_build.autograd import build_graph
import numpy as np

class MatMul:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)

        self.children = [self.a, self.b]
    
    def forward(self):
        if self.a.ndim() < 2 or self.b.ndim() < 2:
            raise ValueError("only matrices are allowed, use dot for dot product and other")
        data = self.a.data @ self.b.data
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        #we are taking into account the broadcasting in the batched matrix multiplication
        if self.a.requires_grad:
            a_data, b_data, out_data, out_grad = self.a.data, self.b.data, self.out.data, self.out.grad.data
            grad = out_grad @ b_data.swapaxes(-1, -2)
            grad = np.sum(grad, axis=tuple(i for i in range(self.out.ndim() - self.a.ndim())))
            grad = np.sum(grad, axis=tuple(i for i, s in enumerate(self.a.shape()) if s == 1), keepdims=True)
            self.a.accumulate_grad(grad)

        if self.b.requires_grad:
            grad = a_data.swapaxes(-1, -2) @ out_grad
            grad = np.sum(grad, axis=tuple(i for i in range(self.out.ndim() - self.b.ndim())))
            grad = np.sum(grad, axis=tuple(i for i, s in enumerate(self.b.shape()) if s == 1), keepdims=True)
            self.b.accumulate_grad(grad)
    
    def __repr__(self):
        return f"MatMul"
