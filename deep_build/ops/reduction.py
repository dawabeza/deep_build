from tkinter import N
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
        a_data, out_grad = self.a.data, self.out.grad.data
        if self.a.requires_grad: #here if no keep dims, we shoud reshape it back for making it right for broadcasting
            if self.dim is None:
                out_grad = np.broadcast_to(out_grad, a_data.shape)
            elif not self.keepdims:
                out_grad = np.expand_dims(out_grad, axis=self.dim)
            else:
                out_grad = self.out.grad.data
            
            #1 for each element
            self.a.accumulate_grad(np.ones_like(self.a.data) * out_grad)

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
        a_data, out_grad = self.a.data, self.out.grad.data
        if self.a.requires_grad:
            if self.dim is None:
                out_grad = np.broadcast_to(out_grad, a_data.shape)
            elif not self.keepdims:
                out_grad = np.expand_dims(out_grad, axis=self.dim)
            
            #derivative of mean: 1 / n, where n is the number of elements in the sum
            self.a.accumulate_grad(1 / np.ones_like(a_data).sum(self.dim, keepdims=True) * np.ones_like(a_data) * out_grad)    

    def __repr__(self):
        return f"Mean: {self.dim}"

class Var:
    def __init__(self, a, dim, keepdims, correction=0):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.keepdims = keepdims
        self.correction = correction
        self.children = [self.a]

    def forward(self):
        data = np.var(self.a.data, axis=self.dim, keepdims=self.keepdims, ddof=self.correction)
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        a_data, out_grad = self.a.data, self.out.grad.data
        if self.a.requires_grad:
            if self.dim is None:
                out_grad = np.broadcast_to(out_grad, a_data.shape)
            elif not self.keepdims:
                out_grad = np.expand_dims(out_grad, axis=self.dim)
            
            #derivative of variance: 2 / n * (x - mean), where n is the number of elements in the sum
            N = 2 / np.ones_like(a_data).sum(self.dim, keepdims=True) - self.correction
            self.a.accumulate_grad(N * (a_data - np.mean(a_data, axis=self.dim, keepdims=True)) * out_grad)    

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
        a_data, out_data, out_grad = self.a.data, self.out.data, self.out.grad.data
        if self.a.requires_grad:
            if self.dim is None:
                out_grad = np.broadcast_to(out_grad, a_data.shape)
                out_data = np.broadcast_to(out_data, a_data.shape)
            elif not self.keepdims:
                out_grad = np.expand_dims(out_grad, axis=self.dim)
                out_data = np.expand_dims(out_data, axis=self.dim)

            #derivative of std: 1 / n * (x - mean) * 1 / std, where n is the number of elements in the sum
            self.a.accumulate_grad(1 / np.ones_like(a_data).sum(self.dim, keepdims=True) * (a_data - np.mean(a_data, axis=self.dim, keepdims=True)) * (1 / out_data) * out_grad)    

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
        a_data, out_grad = self.a.data, self.out.grad.data
        if self.a.requires_grad:
            grad = np.zeros_like(a_data)
            if self.dim is None:
                np.put_along_axis(grad, self.min_indices.flatten(), out_grad, axis=None)
            elif not self.keepdims:
                out_grad = np.expand_dims(out_grad, axis=self.dim)
                np.put_along_axis(grad, self.min_indices, out_grad, axis=self.dim)
            else:
                 np.put_along_axis(grad, self.min_indices, out_grad, axis=self.dim)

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
        a_data, out_grad = self.a.data, self.out.grad.data
        if self.a.requires_grad:
            grad = np.zeros_like(a_data)
            if self.dim is None:
                np.put_along_axis(grad, self.max_indices.flatten(), out_grad, axis=None)
            elif not self.keepdims:
                out_grad = np.expand_dims(out_grad, axis=self.dim)
                np.put_along_axis(grad, self.max_indices, out_grad, axis=self.dim)
            else:
                np.put_along_axis(grad, self.max_indices, out_grad, axis=self.dim)

            self.a.accumulate_grad(grad)

    def __repr__(self):
        return f"Max: {self.dim}"


    