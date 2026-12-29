from deep_build.tensor import Tensor
from deep_build.autograd import build_graph
from deep_build.autograd import GradState
import numpy as np



class Indexing:
    def __init__(self, tensor, index):
        self.tensor = tensor
        self.index = index.data.astype(np.int32) if isinstance(index, Tensor) else index
        self.children = [self.tensor]
    
    def forward(self) -> Tensor:
       data = self.tensor.data[self.index]
       self.out = build_graph(data, self)
       return self.out
    
    def backward(self):
        out_grad = self.out.grad.data
        if self.tensor.requires_grad:
            grad = np.zeros_like(self.tensor.data)
            np.add.at(grad, self.index, out_grad)
            self.tensor.accumulate_grad(grad)
    
    def __repr__(self):
        return f"Indexing: {self.index}"



def set_item(tensor, index, value):

    if tensor.requires_grad and GradState.enabled:
        raise  RuntimeError("can't modify a tensor which requires a gradient inplace")
    
    if isinstance(value, (Tensor)):
        tensor.data[index] = value.data.astype(np.float64)
    else:
        tensor.data[index] = value.astype(np.float64)
