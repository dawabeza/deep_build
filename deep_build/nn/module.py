from deep_build.nn.parameter import Parameter
from deep_build.tensor import Tensor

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


    def state_dict(self):
        state = {
            name: param
            for name, param in self._parameters.items()
        }

        for name, module in self._modules.items():
            state.update({
                f"{name}.{key}": value
                for key, value in module.state_dict().items()
            })

        return state


    def load_state_dict(self, state_dict):
        current_state = self.state_dict()

        if current_state.keys() != state_dict.keys():
            raise ValueError("State dict keys do not match.")

        for name, param in self.named_parameters():
            saved_value = state_dict[name]

            if param.shape() != saved_value.shape():
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"expected {param.shape()}, got {saved_value.shape()}"
                )

            param.data[...] = saved_value.data


    def named_modules(self):
        yield "", self

        for name, module in self._modules.items():
            for child_name, child_module in module.named_modules():
                full_name = (
                    f"{name}.{child_name}"
                    if child_name
                    else name
                )
                yield full_name, child_module

    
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

    