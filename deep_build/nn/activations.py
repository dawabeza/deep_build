from deep_build.nn.module import Module


class ReLU(Module):
    def forward(self, x):
        return x.relu()

class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()

class Tanh(Module):
    def forward(self, x):
        return  x.tanh()

class GELU(Module):
    def forward(self, x):
        return x.gelu()

class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01):
        super().__init__()
        self.negative_slope = negative_slope
    
    def forward(self, x):
        return x.lrelu(self.negative_slope)
