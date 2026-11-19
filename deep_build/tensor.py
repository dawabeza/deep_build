import numpy as np
import deep_build.arithmetic as arithmetic

class Tensor:
    def __init__(self, data, _op=None, requires_grad=False):
        if isinstance(data, (list, np.ndarray)):
            self.data = np.array(data)
        else:
            raise TypeError("Data must be a list or a numpy array.")
        self._op = _op
        self.requires_grad = requires_grad
        self.grad = None if not requires_grad else np.zeros_like(self.data)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return arithmetic.Addition(self, other).forward()

    def __radd__(self, other):
        return self.__add__(other)
    
    

