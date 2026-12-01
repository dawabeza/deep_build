from deep_build.tensor import Tensor
import numpy as np


def mse_loss(pred, target, reduction="mean") -> Tensor:
    if not isinstance(pred, Tensor) or not isinstance(target, Tensor):
        raise TypeError("Both pred and target must be Tensor objects")

    raw = ((pred - target) ** 2)
    if reduction == "mean":
        return raw.mean()
    elif reduction == "sum":
        return raw.sum()
    else:
        return raw

def l1_loss(pred, target, reduction="mean") -> Tensor:
    if not isinstance(pred, Tensor) or not isinstance(target, Tensor):
        raise TypeError("Both pred and target must be Tensor objects")

    raw = (pred - target).abs()
    if reduction == "mean":
        return raw.mean()
    elif reduction == "sum":
        return raw.sum()
    else:
        return raw

def bce_loss(pred, target, reduction="mean"):
    if not isinstance(pred, Tensor) or not isinstance(target, Tensor):
        raise TypeError("Both pred and target must be Tensor objects")
        
    if np.any((target.data < 0) | (target.data > 1)):
        raise ValueError("Target values must be between 0 and 1")

    raw = -(
        target * pred.log() + 
        (1 - target) * (1 - pred).log()
    )

    if reduction == "mean":
        return raw.mean()
    elif reduction == "sum":
        return raw.sum()
    else:
        return raw

def bce_loss_with_logits(pred, target, reduction="mean"):
    from deep_build.ops.activations import BCEWithLogits
    
    return BCEWithLogits(pred, target, reduction=reduction).forward()

#we enforces the law that, always the class probabilities must be the last dimension
def nll_loss(pred, target, reduction="mean"):
    if not isinstance(pred, Tensor) or not isinstance(target, Tensor):
        raise TypeError("Both pred and target must be Tensor objects")
        
    flat_pred = pred.view((-1, pred.shape()[-1]))
    flat_target = target.view((-1,))
    raw_target_probs = flat_pred[np.arange(flat_pred.shape()[0]), flat_target.numpy()]

    if reduction == "mean":
        return (-raw_target_probs).mean() 
    elif reduction == "sum":
        return (-raw_target_probs).sum()
    else:
        return (-raw_target_probs).view(pred.shape()[:-1])


def cross_entropy_loss(logits, target, reduction="mean"):
    if not isinstance(logits, Tensor) or not isinstance(target, Tensor):
        raise TypeError("Both logits and target must be Tensor objects")
        
    normalized = logits.log_softmax()
    return nll_loss(normalized, target, reduction)



