import numpy as np
from graphviz import Digraph


class Tensor:
    def __init__(self, data, _op=None, requires_grad=False):
        if isinstance(data, np.ndarray):
            arr = np.asarray(data)
            if np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float64)
            
            self.data = arr
        else:
            self.data = np.asarray(data).astype(np.float64)
            
        self._op = _op
        self.requires_grad = requires_grad
        self.grad = None
    

    def numpy(self):
        return self.data

    def shape(self):
        return self.data.shape 
    
    def ndim(self):
        return self.data.ndim

    def item(self):
        if self.shape() != ():
            raise ValueError("can't call item() on dimensions other than 0")
        return self.data.item()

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
    
    #bitwise operations
    def __and__(self, other):
        from deep_build.ops.bitwise import And
        return And(self, other).forward()
    
    def __rand__(self, other):
        from deep_build.ops.bitwise import And
        return And(other, self).forward()
    
    def __or__(self, other):
        from deep_build.ops.bitwise import Or
        return Or(self, other).forward()
    
    def __ror__(self, other):
        from deep_build.ops.bitwise import Or
        return Or(other, self).forward()
    
    def __xor__(self, other):
        from deep_build.ops.bitwise import Xor
        return Xor(self, other).forward()
    
    def __rxor__(self, other):
        from deep_build.ops.bitwise import Xor
        return Xor(other, self).forward()
    
    def __lshift__(self, other):
        from deep_build.ops.bitwise import LeftShift
        return LeftShift(self, other).forward()
    
    def __rlshift__(self, other):
        from deep_build.ops.bitwise import LeftShift
        return LeftShift(other, self).forward()
    
    def __rshift__(self, other):
        from deep_build.ops.bitwise import RightShift
        return RightShift(self, other).forward()
    
    def __rrshift__(self, other):
        from deep_build.ops.bitwise import RightShift
        return RightShift(other, self).forward()
    
    def __invert__(self):
        from deep_build.ops.bitwise import Not
        return Not(self).forward()
    
    
    #reduction operations
    def sum(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Sum
        return Sum(self, dim, keepdims).forward()
    
    def mean(self, dim=None, keepdims=False):
        from deep_build.ops.reduction import Mean
        return Mean(self, dim, keepdims).forward()
    
    def var(self, dim=None, keepdims=False, correction=0):
        from deep_build.ops.reduction import Var
        return Var(self, dim, keepdims, correction).forward()
    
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
    
    def t(self):
        from deep_build.ops.shape import Transpose
        if len(self.shape()) != 2:
            raise ValueError("t() is only supported for 2D tensors")
        return Transpose(self, 0, 1).forward()
    
    def flatten(self, start_dim=0, end_dim=-1):
        from deep_build.ops.shape import Flatten
        return Flatten(self, start_dim, end_dim).forward()
    
    def permute(self, dims):
        from deep_build.ops.shape import Permute
        return Permute(self, dims).forward()
    
    def contiguous(self):
        self.data = np.ascontiguousarray(self.data)
        return self

    #indexing operations
    def __getitem__(self, index):
        from deep_build.ops.indexing import Indexing
        return Indexing(self, index).forward()

    def __setitem__(self, index, value):
        from deep_build.ops.indexing import set_item
        set_item(self, index, value)
        
    #logical operators
    def logical_and(self, other):
        from deep_build.ops.logical import AND
        return AND(self, other).forward()
    
    def logical_or(self, other):
        from deep_build.ops.logical import OR
        return OR(self, other).forward()
    
    def logical_not(self):
        from deep_build.ops.logical import NOT
        return NOT(self).forward()
    
    def logical_xor(self, other):
        from deep_build.ops.logical import XOR
        return XOR(self, other).forward()
    
    #linear algebra operations
    def __matmul__(self, other):
        from deep_build.ops.linalg import MatMul
        return MatMul(self, other).forward()
    
    #neural network activations
    def relu(self):
        from deep_build.ops.activations import ReLU
        return ReLU(self).forward()
    
    def lrelu(self, negative_slope=0.01):
        from deep_build.ops.activations import LeakyReLU
        return LeakyReLU(self, negative_slope).forward()
    
    def sigmoid(self):
        from deep_build.ops.activations import Sigmoid
        return Sigmoid(self).forward()
    
    def tanh(self):
        from deep_build.ops.activations import Tanh
        return Tanh(self).forward()
    
    def gelu(self):
        from deep_build.ops.activations import GELU
        return GELU(self).forward()
    
    def log_softmax(self, dim=-1):
        from deep_build.ops.activations import LogSoftmax
        return LogSoftmax(self, dim).forward()
    
    def softmax(self, dim=-1):
        from deep_build.ops.activations import Softmax
        return Softmax(self, dim).forward()
    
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
    

