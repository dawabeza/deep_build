from deep_build.nn.module import Module


class ReLU(Module):
    def forward(self, x):
        self.out = x.relu()
        return self.out

class Sigmoid(Module):
    def forward(self, x):
        self.out = x.sigmoid()
        return self.out

class Tanh(Module):
    def forward(self, x):
        self.out = x.tanh()
        return self.out

class GELU(Module):
    def forward(self, x):
        self.out = x.gelu()
        return self.out

class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope
    
    def forward(self, x):
        self.out = x.lrelu(self.negative_slope)
        return self.out
