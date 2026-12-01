from deep_build.tensor import Tensor
from deep_build.autograd import build_graph, no_grad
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
        #stable sigmoid calculation
        data = 0.5 * (1.0 + np.tanh(0.5 * self.a.data))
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

class LogSoftmax:
    def __init__(self, a, dim=-1):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.children = [self.a]
    
    def forward(self):
        shifted_data = self.a.data - self.a.data.max(axis=self.dim, keepdims=True)
        data = shifted_data - np.log(np.sum(np.exp(shifted_data), axis=self.dim, keepdims=True))
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        #derivative = kronecker_delta(x) - softmax(x)
        out_data, out_grad = self.out.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_grad - np.exp(out_data) * np.sum(out_grad, axis=self.dim, keepdims=True))

    def __repr__(self):
        return f"LogSoftmax"


class Softmax:
    def __init__(self, a, dim=-1):
        self.a = a if isinstance(a, Tensor) else Tensor(a)
        self.dim = dim
        self.children = [self.a]
    
    def forward(self):
        shifted_exp = np.exp(self.a.data - np.max(self.a.data, self.dim, keepdims=True))
        data = shifted_exp / np.sum(shifted_exp, axis=self.dim, keepdims=True)
        self.out = build_graph(data, self)
        return self.out
    
    def backward(self):
        out_data, out_grad = self.out.data, self.out.grad.data
        if self.a.requires_grad:
            self.a.accumulate_grad(out_data * (out_grad - np.sum(out_grad * out_data, axis=self.dim, keepdims=True)))
    
    def __repr__(self):
        return f"Softmax"

class BCEWithLogits:
    def __init__(self, pred, target, reduction="mean"):
        self.pred = pred if isinstance(pred, Tensor) else Tensor(pred)
        self.target = target if isinstance(target, Tensor) else Tensor(target)

        self.reduction = reduction
        self.children = [self.pred, self.target]
    
    def forward(self):
        if not isinstance(self.pred, Tensor) or not isinstance(self.target, Tensor):
            raise TypeError("Both pred and target must be Tensor objects")
    
        if np.any((self.target.data < 0) | (self.target.data > 1)):
            raise ValueError("Target values must be between 0 and 1")
        

        with no_grad():
            loss = (self.pred.relu() - 
                    self.pred * self.target + 
                    (1 + (-self.pred.abs()).exp()).log())

            if self.reduction == "mean":
                loss = loss.mean()
            elif self.reduction == "sum":
                loss = loss.sum()
        
        self.out = build_graph(loss.data, self)
        return self.out
    
    def backward(self):
        if self.pred.requires_grad:
            out_grad = self.out.grad.data
            sigmoid = self.pred.sigmoid()
            grad = (sigmoid.data - self.target.data)
            if self.reduction == "mean":
                grad /= self.pred.data.size
            self.pred.accumulate_grad(grad * out_grad)
    
    def __repr__(self):
        return f"BCEWithLogits"
