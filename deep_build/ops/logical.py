from deep_build.tensor import Tensor

class AND:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(np.logical_and(self.x.data, self.y.data))

class OR:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(np.logical_or(self.x.data, self.y.data))

class NOT:
    def __init__(self, x):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
    
    def forward(self):
        return Tensor(np.logical_not(self.x.data))
        
class XOR:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(np.logical_xor(self.x.data, self.y.data))
    
    