from deep_build.tensor import Tensor
import numpy as np
from deep_build.autograd import build_graph

class Sum:
    def __init__(self, a, dim, keepdims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        data = np.sum(self.a.data, axis=self.dim, keepdims=self.keepdims)
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        if self.a.requires_grad: #here if no keep dims, we shoud reshape it back for making it right for broadcasting
            if self.dim is None:
                grad = np.broadcast_to(self.out.grad.data, self.a.data.shape)
            elif not self.keepdims:
                grad = np.expand_dims(self.out.grad.data, axis=self.dim)
            else:
                grad = self.out.grad.data
            
            #1 for each element
            self.a.accumulate_grad(np.ones_like(self.a.data) * grad)

    def __repr__(self):
        return f"Sum: {self.dim}"

class Mean:
    def __init__(self, a, dim, keepdims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        data = np.mean(self.a.data, axis=self.dim, keepdims=self.keepdims)
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            if self.dim is None:
                grad = np.broadcast_to(self.out.grad.data, self.a.data.shape)
            elif not self.keepdims:
                grad = np.expand_dims(self.out.grad.data, axis=self.dim)
            else:
                grad = self.out.grad.data
            
            #derivative of mean: 1 / n, where n is the number of elements in the sum
            self.a.accumulate_grad(1 / np.ones_like(self.a.data).sum(self.dim, keepdims=True) * np.ones_like(self.a.data) * grad)    

    def __repr__(self):
        return f"Mean: {self.dim}"

class Var:
    def __init__(self, a, dim, keepdims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        data = np.var(self.a.data, axis=self.dim, keepdims=self.keepdims)
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            if self.dim is None:
                grad = np.broadcast_to(self.out.grad.data, self.a.data.shape)
            elif not self.keepdims:
                grad = np.expand_dims(self.out.grad.data, axis=self.dim)
            else:
                grad = self.out.grad.data
            
            #derivative of variance: 2 / n * (x - mean), where n is the number of elements in the sum
            self.a.accumulate_grad(2 / np.ones_like(self.a.data).sum(self.dim, keepdims=True) * (self.a.data - np.mean(self.a.data, axis=self.dim, keepdims=True)) * grad)    

    def __repr__(self):
        return f"Var: {self.dim}"

class Std:
    def __init__(self, a, dim, keepdims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        data = np.std(self.a.data, axis=self.dim, keepdims=self.keepdims)
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            if self.dim is None:
                grad = np.broadcast_to(self.out.grad.data, self.a.data.shape)
                data_out = np.broadcast_to(self.out.data, self.a.data.shape)
            elif not self.keepdims:
                grad = np.expand_dims(self.out.grad.data, axis=self.dim)
                data_out = np.expand_dims(self.out.data, axis=self.dim)
            else:
                grad = self.out.grad.data
                data_out = self.out.data
            
            #derivative of std: 1 / n * (x - mean) * 1 / std, where n is the number of elements in the sum
            self.a.accumulate_grad(1 / np.ones_like(self.a.data).sum(self.dim, keepdims=True) * (self.a.data - np.mean(self.a.data, axis=self.dim, keepdims=True)) * (1 / data_out) * grad)    

    def __repr__(self):
        return f"Std: {self.dim}"


class Min:
    def __init__(self, a, dim, keepdims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        data = np.min(self.a.data, axis=self.dim, keepdims=self.keepdims)
        self.out = build_graph(data, self)
        self.min_indices = self.a.data.argmin(self.dim, keepdims=True)
        return self.out, self.min_indices   
        
    def backward(self):
        if self.a.requires_grad:
            grad = np.zeros_like(self.a.data)
            if self.dim is None:
                np.put_along_axis(grad, self.min_indices.flatten(), 1, axis=None)
            else:
                np.put_along_axis(grad, self.min_indices, 1, axis=self.dim)

            self.a.accumulate_grad(grad)

    def __repr__(self):
        return f"Min: {self.dim}"
    
class Max:
    def __init__(self, a, dim, keepdims):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.children = [self.a]

    def forward(self):
        data = np.max(self.a.data, axis=self.dim, keepdims=self.keepdims)
        self.out = build_graph(data, self)
        self.max_indices = self.a.data.argmax(self.dim, keepdims=True)
        return self.out, self.max_indices   
        
    def backward(self):
        if self.a.requires_grad:
            grad = np.zeros_like(self.a.data)
            if self.dim is None:
                np.put_along_axis(grad, self.max_indices.flatten(), 1, axis=None)
            else:
                np.put_along_axis(grad, self.max_indices, 1, axis=self.dim)

            self.a.accumulate_grad(grad)

    def __repr__(self):
        return f"Max: {self.dim}"


    