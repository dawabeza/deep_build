from deep_build.tensor  import Tensor
import numpy as np


class Optimizer:
    def __init__(self, param_groups):
        self.param_groups = param_groups
    
    def step(self):
        raise NotImplementedError
    
    def zero_grad(self):
        raise NotImplementedError

class SGD(Optimizer):
    def __init__(self, param_groups, lr=0.001, momentum=0.0, weight_decay=0.0, nesterov=False, dampening=0.0):
        super().__init__(param_groups)
        for param_group in self.param_groups:
            param_group.setdefault("lr", lr)
            param_group.setdefault("momentum", momentum)
            param_group.setdefault("weight_decay", weight_decay)
            param_group.setdefault("nesterov", nesterov)
            param_group.setdefault("dampening", dampening)
          
        self.state = {}
    
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]
            dampening = group["dampening"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                #here all the computation is done using numpy without any autograd!
                full_grad = param.grad.data + weight_decay * param.data #including weight decay
                #here we use pytorchs convention. to use dampening only after the first step
                if not id(param) in self.state:
                    buffer = full_grad.copy()
                    self.state[id(param)] = {"velocity_buffer": buffer}
                else:
                    buffer = self.state[id(param)]["velocity_buffer"]
                    buffer = momentum * buffer + (1 - dampening) * full_grad
                    self.state[id(param)]["velocity_buffer"] = buffer

                if nesterov:
                    #the mathematical shortcut is used here to avoid computing the gradient twice
                    update = full_grad + momentum * buffer 
                else:
                    update = buffer
                
                param.data += (-lr * update)

    def zero_grad(self):
        for group in self.param_groups:
            for param in group["params"]:
                param.grad = None

class Adam(Optimizer):
    def __init__(self, param_groups, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(param_groups)
        for param_group in self.param_groups:
            param_group.setdefault("lr", lr)
            param_group.setdefault("betas", betas)
            param_group.setdefault("eps", eps)
            param_group.setdefault("weight_decay", weight_decay)
            param_group.setdefault("step", 0)
          
        self.state = {}
    
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                #here all the computation is done using numpy without any autograd!
                full_grad = param.grad.data + weight_decay * param.data #including weight decay
                state = self.state.setdefault(
                    id(param), {
                    "m_buffer": np.zeros_like(param.data), 
                    "v_buffer": np.zeros_like(param.data),
                    "step" : 0
                    })
                
                state["step"] += 1
                t = state["step"]
                
                m_buffer = state["m_buffer"]
                v_buffer = state["v_buffer"]
                m_buffer = betas[0] * m_buffer + (1 - betas[0]) * full_grad
                v_buffer = betas[1] * v_buffer + (1 - betas[1]) * (full_grad ** 2)

                state["m_buffer"] = m_buffer
                state["v_buffer"] = v_buffer

                #applying bias-correction since EMA starts at 0
                m_hat = m_buffer / (1 - betas[0] ** t)
                v_hat = v_buffer / (1 - betas[1] ** t)
                
                param.data += (-lr / (np.sqrt(v_hat) + eps) * m_hat)

    def zero_grad(self):
        for group in self.param_groups:
            for param in group["params"]:
                param.grad = None

class AdamW(Adam):
    def __init__(self, param_groups, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(param_groups, lr, betas, eps, weight_decay)
    
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for param in group["params"]:
                if param.grad is None:
                    continue

                #here all the computation is done using numpy without any autograd!
                full_grad = param.grad.data
                state = self.state.setdefault(
                    id(param), {
                    "m_buffer": np.zeros_like(param.data), 
                    "v_buffer": np.zeros_like(param.data),
                    "step" : 0
                    })
                
                state["step"] += 1
                t = state["step"]
                
                m_buffer = state["m_buffer"]
                v_buffer = state["v_buffer"]
                m_buffer = betas[0] * m_buffer + (1 - betas[0]) * full_grad
                v_buffer = betas[1] * v_buffer + (1 - betas[1]) * full_grad ** 2

                state["m_buffer"] = m_buffer
                state["v_buffer"] = v_buffer

                #the bias correction
                m_hat = m_buffer / (1 - betas[0] ** t)
                v_hat = v_buffer / (1 - betas[1] ** t)
                
                param.data = (1 - lr * weight_decay) * param.data  - (lr / (np.sqrt(v_hat) + eps)) * m_hat
