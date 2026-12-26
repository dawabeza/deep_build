from deep_build.tensor import Tensor
import numpy as np
import deep_build.nn as nn

rng = np.random.default_rng(42)
np.random.seed(42)

def calculate_gain(non_linearity, param=0.01):
    if non_linearity == "linear" or non_linearity == "conv2d":
        return 1.0
    elif non_linearity == "relu":
        return np.sqrt(2.0)
    elif non_linearity == "leaky_relu":
        return np.sqrt(2.0 / (1 + param**2))
    elif non_linearity == "tanh":
        return 5.0 / 3.0
    elif non_linearity == "sigmoid":
        return 1.0
    else:
        raise ValueError("Unsupported non-linearity")

def zeros_(tensor):
    tensor.data.fill(0.0)

def ones_(tensor):
    tensor.data.fill(1.0)

def uniform_(tensor, low=0.0, high=1.0, random_state=None):
    rng = np.random.default_rng(random_state)
    tensor.data[:] = rng.uniform(low, high, tensor.shape())

def normal_(tensor, mean=0.0, std=1.0, random_state=None):
    rng = np.random.default_rng(random_state)
    tensor.data[:] = rng.normal(mean, std, tensor.shape())

def xavier_uniform_(tensor, gain=1.0, random_state=None, non_linearity=None):
    if tensor.ndim() != 2:
        raise ValueError("xavier_uniform_ only supports 2D tensors")
    
    rng = np.random.default_rng(random_state)
    
    if non_linearity:
        gain = calculate_gain(non_linearity)
    
    fan_out, fan_in = tensor.shape()
    limit = gain * np.sqrt(6.0 / (fan_in + fan_out))
    tensor.data[:] = rng.uniform(-limit, limit, tensor.shape())


def xavier_normal_(tensor, gain=1.0, random_state=None, non_linearity=None):
    if tensor.ndim() != 2:
        raise ValueError("xavier_normal_ only supports 2D tensors")
    
    rng = np.random.default_rng(random_state)
    
    if non_linearity:
        gain = calculate_gain(non_linearity)
    
    fan_out, fan_in = tensor.shape()
    std = gain * np.sqrt(2.0 / (fan_in + fan_out))
    tensor.data[:] = rng.normal(0.0, std, tensor.shape())

def kaiming_uniform_(tensor, gain=1.0, mode="fan_in", non_linearity=None, random_state=None):
    if tensor.ndim() != 2:
        raise ValueError("kaiming_uniform_ only supports 2D tensors")
    if mode not in ["fan_in", "fan_out"]:
        raise ValueError("mode must be 'fan_in' or 'fan_out'")
    
    rng = np.random.default_rng(random_state)
    
    if non_linearity:
        gain = calculate_gain(non_linearity)
    
    fan_out, fan_in = tensor.shape()
    if mode == "fan_in":
        bound = gain * np.sqrt(3.0 / fan_in)
    else:
        bound = gain * np.sqrt(3.0 / fan_out)
    tensor.data[:] = rng.uniform(-bound, bound, tensor.shape())

def kaiming_normal_(tensor, gain=1.0, mode="fan_in", non_linearity=None, random_state=None):
    if tensor.ndim() != 2:
        raise ValueError("kaiming_normal_ only supports 2D tensors")
    if mode not in ["fan_in", "fan_out"]:
        raise ValueError("mode must be 'fan_in' or 'fan_out'")
    
    rng = np.random.default_rng(random_state)
    
    if non_linearity:
        gain = calculate_gain(non_linearity)

    fan_out, fan_in = tensor.shape()
    if mode == "fan_in":
        std = gain * np.sqrt(1.0 / fan_in)
    else:
        std = gain * np.sqrt(1.0 / fan_out)

    tensor.data[:] = rng.normal(0.0, std, tensor.shape())





