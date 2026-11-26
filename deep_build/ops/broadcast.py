from deep_build.tensor import Tensor
import numpy as np
from deep_build.autograd import build_graph

class Broadcast:
    def __init__(self, tensor, target_shape):
        self.tensor = tensor
        self.target_shape = target_shape
        self.children = [self.tensor]

    def forward(self):
        data = np.broadcast_to(self.tensor.data, self.target_shape)
        self.out = build_graph(data, self)
        return self.out
        

    def backward(self):
        out_grad = self.out.grad.data
        if self.tensor.requires_grad:
            #reduce all the broadcasted dimensions and consider which dimensions to keep!
            grad_input = np.sum(out_grad, axis=tuple(i for i in range(self.out.ndim() - self.tensor.ndim())))
            grad_input = np.sum(grad_input, axis=tuple(i for i, s in enumerate(self.tensor.shape()) if s == 1), keepdims=True)
            self.tensor.accumulate_grad(grad_input)

    def __repr__(self):
        return f"Broadcast: {self.target_shape}"


def common_shape(first_shape, second_shape):
    # Determine the common shape for broadcasting
    if len(first_shape) > len(second_shape):
        second_shape = (1,) * (len(first_shape) - len(second_shape)) + second_shape
    elif len(second_shape) > len(first_shape):
        first_shape = (1,) * (len(second_shape) - len(first_shape)) + first_shape

    common_shape = []
    for dim1, dim2 in zip(first_shape, second_shape):
        if dim1 == dim2 or dim1 == 1 or dim2 == 1:
            common_shape.append(max(dim1, dim2))
        else:
            raise ValueError(f"Shapes {first_shape} and {second_shape} are not compatible for broadcasting.")

    return tuple(common_shape)

def broadcast_tensors(a, b):
    shape = common_shape(a.shape(), b.shape())

    if a.shape() != shape:
        a = Broadcast(a, shape).forward()

    if b.shape() != shape:
        b = Broadcast(b, shape).forward()

    return a, b


