from deep_build.tensor import Tensor
from deep_build.autograd import build_graph
import numpy as np


class ReLU:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.maximum(self.a.data, 0)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            x = self.a.data
            out_grad = self.out.grad.data
            self.a.accumulate_grad((x > 0) * out_grad)
    
    def __repr__(self):
        return f"Relu"

class LeakyReLU:
    def __init__(self, a, negative_slope=0.01):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.negative_slope = negative_slope
        self.children = [self.a]
    
    def forward(self):
        data = np.maximum(self.a.data, self.negative_slope * self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            x = self.a.data
            out_grad = self.out.grad.data
            self.a.accumulate_grad(((x > 0) + self.negative_slope * (x <= 0)) * out_grad)
    
    def __repr__(self):
        return f"LeakyRelu(negative_slope={self.negative_slope})"

class GELU:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        self.u = (2 / np.pi) ** 0.5 * (self.a.data + 0.044715 * self.a.data ** 3)
        data = 0.5 * self.a.data * (1 + np.tanh(self.u))
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            x = self.a.data
            tanh_u = np.tanh(self.u)

            grad = (
                0.5 * (1 + tanh_u)
                + 0.5 * x * (1 - tanh_u**2)
                * np.sqrt(2 / np.pi)
                * (1 + 0.134145 * x**2)
            )

            out_grad = self.out.grad.data
            self.a.accumulate_grad(grad * out_grad)

class Sigmoid:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = 1 / (1 + np.exp(-self.a.data))
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            #y = sigmoid(x)
            x = self.a.data
            y = self.out.data
            out_grad = self.out.grad.data
            self.a.accumulate_grad(y * (1 - y) * out_grad)
    
    def __repr__(self):
        return f"Sigmoid"


class Tanh:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.tanh(self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            out = self.out.data
            out_grad = self.out.grad.data
            self.a.accumulate_grad((1 - out ** 2) * out_grad)
    
    def __repr__(self):
        return f"Tanh"
