from deep_build.tensor import Tensor
from deep_build.autograd import build_graph
import numpy as np

class Exponent:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.exp(self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(self.out.data * self.out.grad.data)
    
    def __repr__(self):
        return "Exponent"

class Log:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.log(self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(1 / self.a.data * self.out.grad.data)
    
    def __repr__(self):
        return "Log"

class Sin:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.sin(self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(np.cos(self.a.data) * self.out.grad.data)
    
    def __repr__(self):
        return "Sin"

class Cos:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.cos(self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(-np.sin(self.a.data) * self.out.grad.data)
    
    def __repr__(self):
        return "Cos"

class Tan:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]
    
    def forward(self):
        data = np.tan(self.a.data)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(1 / (np.cos(self.a.data) ** 2) * self.out.grad.data)
    
    def __repr__(self):
        return "Tan"


