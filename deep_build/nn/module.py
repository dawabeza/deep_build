from deep_build.nn.parameter import Parameter

class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.training = True
    
    def __setattr__(self, name, value):
        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, Parameter):
            self._parameters[name] = value
            
        object.__setattr__(self, name, value)
    
    def parameters(self):
        for param in self._parameters.values():
            yield param

        for module in self._modules.values():
            for param in module.parameters():
                yield param
    
    def named_parameters(self):
        for name, value in self._parameters.items():
            yield name, value
        
        for name, module in self._modules.items():
            for param_name, param_value in module.named_parameters():
                yield f"{name}.{param_name}", param_value
    
    def forward(self):
        raise NotImplementedError

    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def zero_grad(self):
        for parameter in self.parameters():
            parameter.grad = None
    
    def train(self):
        for module in self._modules.values():
            module.training = True
        self.training = True
    
    def eval(self):
        for module in self._modules.values():
            module.training = False
        self.training = False

    