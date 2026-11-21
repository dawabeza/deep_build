import numpy as np
from  deep_build.tensor import Tensor
from deep_build.ops.broadcast import Broadcast, broadcast_tensors

class Addition:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data + self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out

    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(self.out.grad.data)
        if self.b.requires_grad:
           self.b.accumulate_grad(self.out.grad.data)

    def __repr__(self):
        return "Addition"
            

class Multiplication:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data * self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            #extracting upstream gradient then deposit to its child nodes
            self.a.accumulate_grad(self.b.data * self.out.grad.data)
        if self.b.requires_grad:
            self.b.accumulate_grad(self.a.data * self.out.grad.data)

    def __repr__(self):
        return "Multiplication"

class Subtraction:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)

        self.children = [self.a, self.b]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data - self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(self.out.grad.data)
        if self.b.requires_grad:
            self.b.accumulate_grad(-1 * self.out.grad.data)
    def __repr__(self):
        return "Subtraction"

class Division:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data / self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(-1 / self.b.data * self.out.grad.data)
        if self.b.requires_grad:
            self.b.accumulate_grad(-self.a.data / (self.b.data ** 2) * self.out.grad.data)

    def __repr__(self):
        return "Division"

class Power:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b  if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data ** self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(self.b.data * (self.a.data ** (self.b.data - 1)) * self.out.grad.data)
        if self.b.requires_grad:
            self.b.accumulate_grad((self.a.data ** self.b.data) * np.log(self.a.data) * self.out.grad.data)

    def __repr__(self):
        return "Power"
               
class AbsoluteValue:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data ** self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )
        return self.out
        
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(np.sign(self.a.data) * self.out.grad.data)
    
    def __repr__(self):
        return "AbsoluteValue"

class Modulus:
    def __init__(self, a, b):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.b = b if isinstance(b, Tensor) else Tensor(b)
        self.a, self.b = broadcast_tensors(self.a, self.b)
        self.children = [self.a, self.b]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data ** self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out

        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(self.out.grad.data)
        if self.b.requires_grad:
            self.b.accumulate_grad(-np.floor_divide(self.a.data, self.b.data) * self.out.grad.data)
            
    def __repr__(self):
        return "Modulus"

class Negation:
    def __init__(self, a):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.children = [self.a]

    def forward(self):
        requires_grad = any(c.requires_grad for c in self.children)
        self.out = Tensor(
            self.a.data ** self.b.data,
            _op=self if requires_grad else None,
            requires_grad=requires_grad
        )

        return self.out
        
    def backward(self):
        if self.a.requires_grad:
            self.a.accumulate_grad(-1 * self.out.grad.data)

    def __repr__(self):
        return "Negation"