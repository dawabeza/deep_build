from deep_build.nn.parameter import Parameter

class Module:
    def __init__(self):
        self._parameters = {}
        self._modules = {}
        self.buffer = {}
        self.training = True
    
    def __setattr__(self, name, value):
        if isinstance(value, Module):
            self._modules[name] = value
        elif isinstance(value, Parameter):
            self._parameters[name] = value
            
        object.__setattr__(self, name, value)
    
    def add_module(self, name, module):
        self._modules[name] = module   

    def remove_module(self, name):
        del self._modules[name]
    
    def state_dict(self):
        state = self._parameters.copy()
        for name, module in self._modules.items():
            state.update({f"{name}.{key}": value for key, value in module.state_dict().items()})
        return state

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

    def named_modules(self):
        for name, module in self._modules.items():
            yield name, module

        for name, module in self._modules.items():
            for child_name, child_value in module.named_modules():
                yield f"{name}.{child_name}", child_value

    
    def forward(self,  *args, **kwargs):
        raise NotImplementedError
    
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def zero_grad(self):
        for parameter in self.parameters():
            parameter.grad = None
    
    def train(self):
        self.training = True
        for module in self._modules.values():
            module.train()
            
    
    def eval(self):
        self.training = False
        for module in self._modules.values():
            module.eval()

    