import numpy as np
import deep_build.tensor as tensor

class  Addition:
    def __init__(self, a, b):
        self.a = a
        self.b = b
    def forward(self):
        if isinstance(self.a, tensor.Tensor) and isinstance(self.b, tensor.Tensor):
            return tensor.Tensor(self.a.data + self.b.data, _op=self)
        else:
            raise TypeError("Operands must be Tensors.")
        
    def backward(self, grad_output):
        if self.a.requires_grad:
            self.a.grad += grad_output
        if self.b.requires_grad:
            self.b.grad += grad_output

    

        