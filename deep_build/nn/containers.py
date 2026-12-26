from deep_build.tensor import Tensor
from deep_build.nn.module import Module


class ModuleList(Module):
    def __init__(self, modules=None):
        super().__init__()
        if modules is None:
            modules = []
        for module in modules:
            if not isinstance(module, Module):
                raise TypeError(f"ModuleList items must be Module instances, got {type(module)}")
            self.add_module(str(len(self._modules)), module)
    
    def append(self, module):
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList items must be Module instances, got {type(module)}")
        self.add_module(str(len(self._modules)), module)
    


    def extend(self, modules):
        for module in modules:
            self.append(module)

    def __len__(self):
        return len(self._modules)
    
    def __getitem__(self, idx):
        idx = idx if idx >= 0 else len(self._modules) + idx
        name = str(idx)
        if not name in self._modules:
            raise IndexError(f"ModuleList index {idx} out of range")
        
        return self._modules[name]
    
    def __setitem__(self, idx, module):
        idx = idx if idx >= 0 else len(self._modules) + idx
        name = str(idx)
        if not name in self._modules:
            raise IndexError(f"ModuleList index {idx} out of range")
        
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList items must be Module instances, got {type(module)}")

        self._modules[name] = module
    
    def __iter__(self):
        return iter(self._modules.values())
    
    def __contains__(self, item):
        return item in self._modules.values()


class Sequential(Module):
    def __init__(self, modules=None):
        super().__init__()
        if modules is None:
            modules = []
        for module in modules:
            if not isinstance(module, Module):
                raise TypeError(f"ModuleList items must be Module instances, got {type(module)}")
            self.add_module(str(len(self._modules)), module)
    
    def append(self, module):
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList items must be Module instances, got {type(module)}")
        self.add_module(str(len(self._modules)), module)


    def extend(self, modules):
        for module in modules:
            self.append(module)
    
    def forward(self, x):
        for module in self._modules.values():
            x = module(x)
        self.out = x
        return x
    
    def __len__(self):
        return len(self._modules)
    
    def __getitem__(self, idx):
        idx = idx if idx >= 0 else len(self._modules) + idx
        name = str(idx)
        if not name in self._modules:
            raise IndexError(f"ModuleList index {idx} out of range")
        
        return self._modules[name]
    
    def __setitem__(self, idx, module):
        idx = idx if idx >= 0 else len(self._modules) + idx
        name = str(idx)
        if not name in self._modules:
            raise IndexError(f"ModuleList index {idx} out of range")
        
        if not isinstance(module, Module):
            raise TypeError(f"ModuleList items must be Module instances, got {type(module)}")

        self._modules[name] = module
    
    def __iter__(self):
        return iter(self._modules.values())
    
    def __contains__(self, item):
        return item in self._modules.values()


class ModuleDict(Module):
    def __init__(self, modules=None):
        super().__init__()
        if modules is None:
            modules = {}
        for key, module in modules.items():
            if not isinstance(module, Module):
                raise TypeError(f"ModuleDict items must be Module instances, got {type(module)}")
            self.add_module(key, module)
    
    def items(self):
        return self._modules.items()
    
    def keys(self):
        return self._modules.keys()
    
    def values(self):
        return self._modules.values()
    
    def __getitem__(self, key):
        if key not in self._modules:
            raise KeyError(f"ModuleDict key {key} not found")
        return self._modules[key]
    
    def __setitem__(self, key, module):
        if not isinstance(module, Module):
            raise TypeError(f"ModuleDict items must be Module instances, got {type(module)}")
        self.add_module(key, module)
        
    def __delitem__(self, key):
        if key not in self._modules:
            raise KeyError(f"ModuleDict key {key} not found")
        del self._modules[key]
    
    def __iter__(self):
        return iter(self._modules.keys())
    
    def __len__(self):
        return len(self._modules)
    
    def __contains__(self, key):
        return key in self._modules