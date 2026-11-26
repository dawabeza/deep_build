import numpy as np
from  deep_build.tensor import Tensor
from deep_build.ops.broadcast import Broadcast, broadcast_tensors
from deep_build.autograd import build_graph

class Addition:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        data = self.a.data + self.b.data
        self.out = build_graph(data, self)
        return self.out

    def backward(self):
        if self.a.requires_grad:
            out_grad = self.out.grad.data
            self.a.accumulate_grad(out_grad)
        if self.b.requires_grad:
            out_grad = self.out.grad.data
            self.b.accumulate_grad(out_grad)

    def __repr__(self):
        return "Addition"
            

class Multiplication:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        data = self.a.data * self.b.data
        self.out = build_graph(data, self)

        return self.out
        
    def backward(self):
        a_data, b_data, out_grad = self.a.data, self.b.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(b_data * out_grad)
        if self.b.requires_grad:
            self.b.accumulate_grad(a_data * out_grad)

    def __repr__(self):
        return "Multiplication"

class Subtraction:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)

        self.children = [self.a, self.b]

    def forward(self):
        data = self.a.data - self.b.data
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            out_grad = self.out.grad.data
            self.a.accumulate_grad(out_grad)
        if self.b.requires_grad:
            out_grad = self.out.grad.data
            self.b.accumulate_grad(-1 * out_grad)
    def __repr__(self):
        return "Subtraction"

class Division:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        data = self.a.data / self.b.data
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        a_data, b_data, out_grad = self.a.data, self.b.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(1 / b_data * out_grad)
        if self.b.requires_grad:
            self.b.accumulate_grad(-a_data / (b_data ** 2) * out_grad)

    def __repr__(self):
        return "Division"

class Power:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b  if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        data = self.a.data ** self.b.data
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        a_data, b_data, out_grad = self.a.data, self.b.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(b_data * (a_data ** (b_data - 1)) * out_grad)
        if self.b.requires_grad:
            self.b.accumulate_grad((a_data ** b_data) * np.log(a_data) * out_grad)

    def __repr__(self):
        return "Power"
               
class AbsoluteValue:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]

    def forward(self):
        data = np.abs(self.a.data)
        self.out = build_graph(data, self)
        return self.out

    def backward(self):
        a_data, out_grad = self.a.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(np.sign(a_data) * out_grad)

    def __repr__(self):
        return "AbsoluteValue"

class Modulus:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        data = self.a.data % self.b.data
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        a_data, b_data, out_grad = self.a.data, self.b.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad)
        if self.b.requires_grad:
            self.b.accumulate_grad(-np.floor_divide(a_data, b_data) * out_grad)
            
    def __repr__(self):
        return "Modulus"

class Negation:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]

    def forward(self):
        data = -self.a.data
        self.out = build_graph(data, self)
        return self.out
        
    def backward(self):
        out_grad = self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(-1 * out_grad)

    def __repr__(self):
        return "Negation"