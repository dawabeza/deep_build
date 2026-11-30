from deep_build.tensor import Tensor


def mse_loss(pred, target, reduction="mean") -> Tensor:
    raw = ((pred - target) ** 2)
    if reduction == "mean":
        return raw.mean()
    elif reduction == "sum":
        return raw.sum()
    else:
        return raw

def l1_loss(pred, target, reduction="mean") -> Tensor:
    raw = (pred - target).abs()
    if reduction == "mean":
        return raw.mean()
    elif reduction == "sum":
        return raw.sum()
    else:
        return raw

def bce_loss(pred, target, reduction="mean"):
    if np.any(target < 0 | target > 1):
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


def log_softmax(logits):
    return logits - logits.exp().sum(axis=-1, keepdims=True).log()

def nll_loss(pred, target, reduction="mean"):
    flat_pred = pred.view(-1, pred.shape()[-1])
    flat_target = target.view(-1)
    raw_target_probs = flat_pred[np.arange(flat_pred.shape[0]), flat_target]

    if reduction == "mean":
        return raw_target_probs.log().mean() 
    elif reduction == "sum":
        return raw_target_probs.log().sum()
    else:
        return raw_target_probs.log()




def cross_entropy_loss(pred, target, reduction="mean"):
    pass


