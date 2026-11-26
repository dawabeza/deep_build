from deep_build.tensor import Tensor
from deep_buil.nn import Module



class ReLU(Module):
    def forward(self, x):
        return x.relu()
