from deep_build.tensor import Tensor
import numpy as np

def zeros(shape, requires_grad=False):
    return Tensor(np.zeros(shape), requires_grad=requires_grad)

def zeros_like(tensor, requires_grad=False):
    return Tensor(np.zeros_like(tensor.data), requires_grad=requires_grad)

def ones(shape, requires_grad=False):
    return Tensor(np.ones(shape), requires_grad=requires_grad)

def ones_like(tensor, requires_grad=False):
    return Tensor(np.ones_like(tensor.data), requires_grad=requires_grad)

def randn(shape, requires_grad=False):
    return Tensor(np.random.randn(*shape), requires_grad=requires_grad)

def rand(shape, requires_grad=False):
    return Tensor(np.random.rand(*shape), requires_grad=requires_grad)

def randint(shape, low, high, requires_grad=False):
    return Tensor(np.random.randint(low, high, size=shape), requires_grad=requires_grad)