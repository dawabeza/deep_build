import numpy as np
from graphviz import Digraph


class Tensor:
    def __init__(self, data, _op=None, requires_grad=False):
        self.data = np.array(data, dtype=data.dtype if hasattr(data, 'dtype') else np.float64)
        self._op = _op
        self.requires_grad = requires_grad
        self.grad = None

    def shape(self):
        return self.data.shape 
    
    def ndim(self):
        return self.data.ndim

    def __neg__(self):
        from deep_build.ops.arithmetic import Negation
        return Negation(self).forward()

    def __add__(self, other):
        from deep_build.ops.arithmetic import Addition
        return Addition(self, other).forward()

    def __radd__(self, other):
        from deep_build.ops.arithmetic import Addition
        return Addition(self, other).forward()
    
    def __sub__(self, other):
        from deep_build.ops.arithmetic import Subtraction
        return Subtraction(self, other).forward()
    
    def __rsub__(self, other):
        from deep_build.ops.arithmetic import Subtraction
        return Subtraction(other, self).forward()

    def __mul__(self, other):
        from deep_build.ops.arithmetic import Multiplication
        return Multiplication(self, other).forward()

    def __rmul__(self, other):
        from deep_build.ops.arithmetic import Multiplication
        return Multiplication(self, other).forward()
    
    def __truediv__(self, other):
        from deep_build.ops.arithmetic import Division
        return Division(self, other).forward()

    def __rtruediv__(self, other):
        from deep_build.ops.arithmetic import Division
        return Division(other, self).forward()

    def __pow__(self, power):
        from deep_build.ops.arithmetic import Power
        return Power(self, power).forward()

    def __mod__(self, other):
        from deep_build.ops.arithmetic import Modulus
        return Modulus(self, other).forward()
    
    def __abs__(self):
        from deep_build.ops.arithmetic import AbsoluteValue
        return AbsoluteValue(self).forward()
    
    def abs(self):
        from deep_build.ops.arithmetic import AbsoluteValue
        return  AbsoluteValue(self).forward()
    
    #comparison operations
    def __gt__(self, other):
        from deep_build.ops.compare import GreaterThan
        return GreaterThan(self, other).forward()
    
    def __lt__(self, other):
        from deep_build.ops.compare import LessThan
        return LessThan(self, other).forward()
    
    def __eq__(self, other):
        from deep_build.ops.compare import Equal
        return Equal(self, other).forward()
    
    def __ne__(self, other):
        from deep_build.ops.compare import NotEqual
        return NotEqual(self, other).forward()
    
    def __ge__(self, other):
        from deep_build.ops.compare import GreaterEqual
        return GreaterEqual(self, other).forward()
    
    def __le__(self, other):
        from deep_build.ops.compare import LessEqual
        return LessEqual(self, other).forward()
    
    #reduction operations
    def sum(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Sum
        return Sum(self, dim, keepdims).forward()
    
    def mean(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Mean
        return Mean(self, dim, keepdims).forward()
    
    def var(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Var
        return Var(self, dim, keepdims).forward()
    
    def std(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Std
        return Std(self, dim, keepdims).forward()
    
    def min(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Min
        values, indices = Min(self, dim, keepdims).forward()
        return values, indices
    
    def max(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Max
        values, indices = Max(self, dim, keepdims).forward()
        return values, indices
    
    #mathematical functions
    def exp(self):
        from deep_build.ops.math import Exponent
        return Exponent(self).forward()
    
    def log(self):
        from deep_build.ops.math import Log
        return Log(self).forward()
    
    def sin(self):
        from deep_build.ops.math import Sin
        return Sin(self).forward()
    
    def cos(self):
        from deep_build.ops.math import Cos
        return Cos(self).forward()
    
    def tan(self):
        from deep_build.ops.math import Tan
        return Tan(self).forward()
    
    #shape related function
    def reshape(self, shape):
        from deep_build.ops.shape import Reshape
        return Reshape(self, shape).forward()
    
    def view(self, shape):
        from deep_build.ops.shape import View
        return View(self, shape).forward()
    
    def squeeze(self, dim=None):
        from deep_build.ops.shape import Squeeze
        return Squeeze(self, dim).forward()
    
    def unsqueeze(self, dim):
        from deep_build.ops.shape import Unsqueeze
        return Unsqueeze(self, dim).forward()
    
    def transpose(self, dim1, dim2):
        from deep_build.ops.shape import Transpose
        return Transpose(self, dim1, dim2).forward()
    
    def flatten(self, start_dim=0, end_dim=-1):
        from deep_build.ops.shape import Flatten
        return Flatten(self, start_dim, end_dim).forward()
    
    def permute(self, dims):
        from deep_build.ops.shape import Permute
        return Permute(self, dims).forward()
    
    #indexing operations
    def __getitem__(self, index):
        from deep_build.ops.indexing import Indexing
        return Indexing(self, index).forward()

    def __setitem__(self, index, value):
        from deep_build.ops.indexing import set_item
        set_item(self, index, value)
    
    def split(self, split_size_or_split_pos, dim=0):
        from deep_build.ops.indexing import Split
        return Split(self, split_size_or_split_pos, dim).forward()
    
    def gather(self, index, dim):
        from deep_build.ops.indexing import Gather
        return Gather(self, index, dim).forward()
    
    #autograd related
    def accumulate_grad(self, grad):
        if  not self.requires_grad:
            return

        if self.grad is None:
            self.grad = Tensor(np.zeros_like(self.data))
            
        self.grad.data += grad

        
        
    #local backward method to compute gradients for this tensor
    def _backward(self):
        if self._op is not None:
            self._op.backward()

    
    #the function that intiate the backpropagation process
    def backward(self, grad=None):
        from deep_build import autograd
        autograd.backward(self, grad)

    def visualize(self):
        from deep_build import autograd
        dot = autograd.visualize(self)
        return dot

    def __repr__(self):
        return f"Tensor(data={self.data}, requires_grad={self.requires_grad})"
    

