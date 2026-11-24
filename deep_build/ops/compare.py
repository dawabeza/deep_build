from deep_build.tensor import Tensor

class GreaterThan:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else  Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data > self.y.data)

class LessThan:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else  Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data < self.y.data)

class Equal:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else  Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data == self.y.data)

class NotEqual:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else  Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data != self.y.data)

class GreaterEqual:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else  Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data >= self.y.data)

class LessEqual:
    def __init__(self, x, y):
        self.x = x if isinstance(x, Tensor) else  Tensor(x)
        self.y = y if isinstance(y, Tensor) else Tensor(y)
    
    def forward(self):
        return Tensor(self.x.data <= self.y.data)
