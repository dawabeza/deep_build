from deep_build.tensor import Tensor
import numpy as np


class Sum:
    def __init__(self, a, dim=None, keepdims=False):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data.sum(self.dim, keepdims=self.keepdims),
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(np.ones_like(self.a.data) * self.out.grad.data)

    def __repr__(self):
        return f"Sum: {self.dim}"

class Mean:
    def __init__(self, a, dim=None, keepdims=False):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data.mean(self.dim, keepdims=self.keepdims),
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(1 / np.ones_like(self.a.data).sum(self.dim) * np.ones_like(self.a.data) * self.out.grad.data)    

    def __repr__(self):
        return f"Mean: {self.dim}"


class Min:
    def __init__(self, a, dim=None, keepdims=False):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data.min(self.dim, keepdims=self.keepdims),
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        self.min_indices = self.a.data.argmin(self.dim, keepdims=True)
        return self.out, self.min_indices   
        
    def backward(self):
        if self.a.requires_grad:
            grad = torch.zeros_like(self.a.data)
            np.put_along_axis(grad, self.min_indices, 1, axis=self.dim)
            self.a.accumulate_grad(grad)

    def __repr__(self):
        return f"Min: {self.dim}"
    
class Max:
    def __init__(self, a, dim=None, keepdims=False):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data.max(self.dim, keepdims=self.keepdims),
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        self.max_indices = self.a.data.argmax(self.dim, keepdims=True)
        return self.out, self.max_indices   
        
    def backward(self):
        if self.a.requires_grad:
            grad = torch.zeros_like(self.a.data)
            np.put_along_axis(grad, self.max_indices, 1, axis=self.dim)
            self.a.accumulate_grad(grad)

    def __repr__(self):
        return f"Max: {self.dim}"


    