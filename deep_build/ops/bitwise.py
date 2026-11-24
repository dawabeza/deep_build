from deep_build.tensor import Tensor

class And:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data & self.y.data)

class Or:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data | self.y.data)


class Not:
    def __init__(self, x):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
    
    def forward(self):
        return Tensor(~self.x.data)

class Xor:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data ^ self.y.data)

class LeftShift:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data << self.y.data)

class RightShift:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data >> self.y.data)

