import deep_build.initialization as init
from deep_build.nn.parameter import Parameter
from deep_build.nn.module import Module
import numpy as np

class LayerNorm(Module):
    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape if isinstance(normalized_shape, tuple) else (normalized_shape,)
        self.eps = eps
        self.weight = Parameter(np.ones(self.normalized_shape))
        self.bias = Parameter(np.zeros(self.normalized_shape))
    
    def forward(self, x):
        if len(self.normalized_shape) > len(x.shape()):
            raise ValueError(f"normalized_shape must be a subset of the input shape, got {self.normalized_shape} for input shape {x.shape()}")
        
        dim_diff = len(x.shape()) - len(self.normalized_shape)
        if x.shape()[dim_diff:] != self.normalized_shape:
            raise ValueError(f"normalized_shape must match the last {len(self.normalized_shape)} dimensions of the input, got {self.normalized_shape} for input shape {x.shape()}")

        # Calculate mean and variance
        mean = x.mean(dim=tuple(range(dim_diff, len(x.shape()))), keepdims=True)
        var = x.var(dim=tuple(range(dim_diff, len(x.shape()))), keepdims=True)
        
        # Normalize
        x_norm = (x - mean) / ((var + self.eps) ** 0.5)
        
        # Scale and shift
        self.out = self.weight * x_norm + self.bias
        return self.out


class BatchNorm1d(Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features if isinstance(num_features, tuple) else (num_features,)
        self.eps = eps
        self.momentum = momentum
        self.gamma = Parameter(np.ones(self.num_features))
        self.beta = Parameter(np.zeros(self.num_features))
        self.running_mean = init.zeros(self.num_features)
        self.running_var = init.ones(num_features)
    
    def forward(self, x):
        if x.shape()[1] != self.num_features[0]:
            raise ValueError(f"num_features must match the number of features in the input, got {self.num_features} for input shape {x.shape()}")

        if self.training:
            # Calculate batch statistics
            if len(x.shape()) == 2:
                batch_mean = x.mean(dim=0, keepdims=True)
                batch_var = x.var(dim=0, keepdims=True)
                unbiased_var = x.var(dim=0, keepdims=True, correction=1)
            elif len(x.shape()) == 3:
                batch_mean = x.mean(dim=(0, 2), keepdims=True)
                batch_var = x.var(dim=(0, 2), keepdims=True)
                unbiased_var = x.var(dim=(0, 2), keepdims=True, correction=1)
            else:
                raise ValueError(f"Unsupported shape: {x.shape()} for BatchNormalization")
            

            # Update running statistics
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean.view(-1)
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * unbiased_var.view(-1)

            x_norm = (x - batch_mean) / ((batch_var + self.eps) ** 0.5)
        else:
            # Use running statistics
            x_norm = (x - self.running_mean) / ((self.running_var + self.eps) ** 0.5)
        
        

        # Scale and shift
        #the transpose is requires to make broadcasting work and to comply with pytorchs interface
        if len(x.shape()) == 2:
            return (self.gamma * x_norm + self.beta)

        return (self.gamma * x_norm.transpose(-1, -2) + self.beta).transpose(-1, -2)