from deep_build.tensor import Tensor
from deep_build.autograd import build_graph
import numpy as np

class Reshape:
    def __init__(self, a, shape):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.shape = shape
        self.children = [self.a]
    
    def forward(self):
        data = self.a.data.reshape(self.shape)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_grad = self.out.grad.data

        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad.reshape(self.a.shape()))
    
    def __repr__(self):
        return f"Reshape: {self.shape}"

class View:
    def __init__(self, a, shape):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.shape = shape
        self.children = [self.a]
    
    def forward(self):
        data = self.a.data.reshape(self.shape, copy=False)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_grad = self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad.reshape(self.a.shape()))
    
    def __repr__(self):
        return f"View: {self.shape}"

class Squeeze:
    def __init__(self, a, dim=None):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.children = [self.a]
    
    def forward(self):
        data = self.a.data.squeeze(self.dim)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_grad = self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad.reshape(self.a.shape()))
    
    def __repr__(self):
        return f"Squeeze: {self.dim}"

class Unsqueeze:
    def __init__(self, a, dim):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.children = [self.a]
    
    def forward(self):
        data = np.expand_dims(self.a.data, self.dim)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_grad = self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad.squeeze(self.dim))
    
    def __repr__(self):
        return f"Unsqueeze: {self.dim}"

class Transpose:
    def __init__(self, a, dim1, dim2):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim1 = dim1
        self.dim2 = dim2
        self.children = [self.a]
    
    def forward(self):
        data = np.swapaxes(self.a.data, self.dim1, self.dim2)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_grad = self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad.swapaxes(self.dim1, self.dim2))
    
    def __repr__(self):
        return f"Transpose: {self.dim1}, {self.dim2}"


class Permute:
    def __init__(self, a, dims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dims = dims
        self.children = [self.a]
    
    def forward(self):
        data = np.transpose(self.a.data, self.dims)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_grad = self.out.grad.data
        if self.a.requires_grad:
            inverse_dims = np.argsort(self.dims)
            self.a.accumulate_grad(out_grad.transpose(inverse_dims))
    
    def __repr__(self):
        return f"Permute: {self.dims}"


