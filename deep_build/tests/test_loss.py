import numpy as np
import pytest
import torch
import torch.nn.functional as F

from deep_build.tensor import Tensor

# Adjust this import to your actual functional module.
from deep_build.nn.loss import (
    mse_loss,
    l1_loss,
    bce_loss,
    bce_loss_with_logits,
    nll_loss,
    cross_entropy_loss,
)


DTYPE = torch.float64
RTOL = 1e-7
ATOL = 1e-9


def random_data(shape, seed=42):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape)


def assert_close(actual, expected):
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=RTOL,
        atol=ATOL,
    )


# ============================================================
# MSE LOSS
# ============================================================

@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_mse_loss_forward(shape, reduction):
    pred_data = random_data(shape)
    target_data = random_data(shape, seed=123)

    pred = Tensor(pred_data)
    target = Tensor(target_data)

    actual = mse_loss(pred, target, reduction=reduction).numpy()

    t_pred = torch.tensor(pred_data, dtype=DTYPE)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    expected = F.mse_loss(t_pred, t_target, reduction=reduction).numpy()

    assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_mse_loss_backward(shape, reduction):
    pred_data = random_data(shape)
    target_data = random_data(shape, seed=123)

    pred = Tensor(pred_data, requires_grad=True)
    target = Tensor(target_data)

    loss = mse_loss(pred, target, reduction=reduction)
    loss.backward()

    actual_grad = pred.grad.numpy()

    t_pred = torch.tensor(pred_data, dtype=DTYPE, requires_grad=True)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    t_loss = F.mse_loss(t_pred, t_target, reduction=reduction)
    t_loss.backward()

    assert_close(actual_grad, t_pred.grad.numpy())


# ============================================================
# L1 LOSS
# ============================================================

@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_l1_loss_forward(shape, reduction):
    pred_data = random_data(shape)
    target_data = random_data(shape, seed=123)

    pred = Tensor(pred_data)
    target = Tensor(target_data)

    actual = l1_loss(pred, target, reduction=reduction).numpy()

    t_pred = torch.tensor(pred_data, dtype=DTYPE)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    expected = F.l1_loss(t_pred, t_target, reduction=reduction).numpy()

    assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_l1_loss_backward(shape, reduction):
    pred_data = random_data(shape)
    target_data = random_data(shape, seed=123)

    # Avoid equality because L1 is nondifferentiable at zero.
    pred_data += 0.5

    pred = Tensor(pred_data, requires_grad=True)
    target = Tensor(target_data)

    loss = l1_loss(pred, target, reduction=reduction)
    loss.backward()

    actual_grad = pred.grad.numpy()

    t_pred = torch.tensor(pred_data, dtype=DTYPE, requires_grad=True)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    t_loss = F.l1_loss(t_pred, t_target, reduction=reduction)
    t_loss.backward()

    assert_close(actual_grad, t_pred.grad.numpy())


# ============================================================
# BINARY CROSS ENTROPY
# ============================================================

@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("shape", [
    (),
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_bce_loss_forward(shape, reduction):
    rng = np.random.default_rng(42)

    pred_data = rng.uniform(0.1, 0.9, size=shape)
    target_data = rng.integers(0, 2, size=shape).astype(np.float64)

    pred = Tensor(pred_data)
    target = Tensor(target_data)

    actual = bce_loss(pred, target, reduction=reduction).numpy()

    t_pred = torch.tensor(pred_data, dtype=DTYPE)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    expected = F.binary_cross_entropy(
        t_pred, t_target, reduction=reduction
    ).numpy()

    assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_bce_loss_backward(shape, reduction):
    rng = np.random.default_rng(42)

    pred_data = rng.uniform(0.1, 0.9, size=shape)
    target_data = rng.integers(0, 2, size=shape).astype(np.float64)

    pred = Tensor(pred_data, requires_grad=True)
    target = Tensor(target_data)

    loss = bce_loss(pred, target, reduction=reduction)
    loss.backward()

    actual_grad = pred.grad.numpy()

    t_pred = torch.tensor(pred_data, dtype=DTYPE, requires_grad=True)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    t_loss = F.binary_cross_entropy(
        t_pred, t_target, reduction=reduction
    )
    t_loss.backward()

    assert_close(actual_grad, t_pred.grad.numpy())


# ============================================================
# BINARY CROSS ENTROPY WITH LOGITS
# ============================================================

@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("shape", [
    (),
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_bce_with_logits_forward(shape, reduction):
    rng = np.random.default_rng(42)

    logits_data = rng.standard_normal(shape)
    target_data = rng.integers(0, 2, size=shape).astype(np.float64)

    logits = Tensor(logits_data)
    target = Tensor(target_data)

    actual = bce_loss_with_logits(
        logits, target, reduction=reduction
    ).numpy()

    t_logits = torch.tensor(logits_data, dtype=DTYPE)
    t_target = torch.tensor(target_data, dtype=DTYPE)

    expected = F.binary_cross_entropy_with_logits(
        t_logits, t_target, reduction=reduction
    ).numpy()

    assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
])
def test_bce_with_logits_backward(shape, reduction):
    rng = np.random.default_rng(42)

    logits_data = rng.standard_normal(shape)
    target_data = rng.integers(0, 2, size=shape).astype(np.float64)

    logits = Tensor(logits_data, requires_grad=True)
    target = Tensor(target_data)

    loss = bce_loss_with_logits(
        logits, target, reduction=reduction
    )
    loss.backward()

    actual_grad = logits.grad.numpy()

    t_logits = torch.tensor(
        logits_data, dtype=DTYPE, requires_grad=True
    )
    t_target = torch.tensor(target_data, dtype=DTYPE)

    t_loss = F.binary_cross_entropy_with_logits(
        t_logits, t_target, reduction=reduction
    )
    t_loss.backward()

    assert_close(actual_grad, t_logits.grad.numpy())


def test_bce_with_logits_numerical_stability():
    logits_data = np.array([
        -1000.0,
        -100.0,
        0.0,
        100.0,
        1000.0,
    ])

    target_data = np.array([
        0.0, 1.0, 1.0, 0.0, 1.0
    ])

    logits = Tensor(logits_data, requires_grad=True)
    target = Tensor(target_data)

    loss = bce_loss_with_logits(logits, target)
    loss.backward()

    assert np.isfinite(loss.numpy()).all()
    assert np.isfinite(logits.grad.numpy()).all()

    t_logits = torch.tensor(
        logits_data, dtype=DTYPE, requires_grad=True
    )
    t_target = torch.tensor(target_data, dtype=DTYPE)

    expected = F.binary_cross_entropy_with_logits(
        t_logits, t_target
    )
    expected.backward()

    assert_close(loss.numpy(), expected.detach().numpy())
    assert_close(logits.grad.numpy(), t_logits.grad.numpy())


# ============================================================
# NLL LOSS
# ============================================================

@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 3, 4, 5),
])
def test_nll_loss_forward(shape, reduction):
    rng = np.random.default_rng(42)

    num_classes = shape[-1]
    target_shape = shape[:-1]

    # Generate normalized log probabilities.
    logits = rng.standard_normal(shape)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(
        np.exp(shifted).sum(axis=-1, keepdims=True)
    )

    targets = Tensor(rng.integers(
        0, num_classes, size=target_shape
    ))

    actual = nll_loss(
        Tensor(log_probs),
        targets,
        reduction=reduction,
    ).numpy()

    t_log_probs = torch.tensor(log_probs, dtype=DTYPE)
    t_targets = torch.tensor(targets.numpy(), dtype=torch.long)

    # PyTorch expects classes in dimension 1.
    # Move our final class dimension to dimension 1.
    if len(shape) > 2:
        permutation = (
            0,
            len(shape) - 1,
            *range(1, len(shape) - 1),
        )
        t_log_probs = t_log_probs.permute(*permutation)

    expected = F.nll_loss(
        t_log_probs,
        t_targets,
        reduction=reduction,
    ).numpy()

    assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 3, 4, 5),
])
def test_nll_loss_backward(shape, reduction):
    rng = np.random.default_rng(42)

    num_classes = shape[-1]
    target_shape = shape[:-1]

    logits = rng.standard_normal(shape)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(
        np.exp(shifted).sum(axis=-1, keepdims=True)
    )

    targets = Tensor(rng.integers(
        0, num_classes, size=target_shape
    ))
    log_probs_tensor = Tensor(log_probs, requires_grad=True)

    loss = nll_loss(
        log_probs_tensor,
        targets,
        reduction=reduction,
    )
    loss.backward()

    actual_grad = log_probs_tensor.grad.numpy()

    t_log_probs = torch.tensor(
        log_probs, dtype=DTYPE, requires_grad=True
    )
    t_targets = torch.tensor(targets.numpy(), dtype=torch.long)

    if len(shape) > 2:
        permutation = (
            0,
            len(shape) - 1,
            *range(1, len(shape) - 1),
        )
        t_log_probs_p = t_log_probs.permute(*permutation).contiguous()
    else:
        t_log_probs_p = t_log_probs

    t_loss = F.nll_loss(
        t_log_probs_p,
        t_targets,
        reduction=reduction,
    )
    t_loss.backward()

    expected_grad = t_log_probs.grad 

    # Compare in our (..., C) layout.
    expected_grad = t_log_probs.grad

    assert_close(actual_grad, expected_grad.numpy())


# ============================================================
# CROSS ENTROPY LOSS
# ============================================================

@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 3, 4, 5),
])
def test_cross_entropy_forward(shape, reduction):
    rng = np.random.default_rng(42)

    num_classes = shape[-1]
    target_shape = shape[:-1]

    logits_data = rng.standard_normal(shape)
    targets = Tensor(rng.integers(
        0, num_classes, size=target_shape
    ))

    actual = cross_entropy_loss(
        Tensor(logits_data),
        targets,
        reduction=reduction,
    ).numpy()

    t_logits = torch.tensor(logits_data, dtype=DTYPE)
    t_targets = torch.tensor(targets.numpy(), dtype=torch.long)

    # Convert (..., C) into PyTorch's (N, C, ...)
    if len(shape) > 2:
        permutation = (
            0,
            len(shape) - 1,
            *range(1, len(shape) - 1),
        )
        t_logits = t_logits.permute(*permutation)

    expected = F.cross_entropy(
        t_logits,
        t_targets,
        reduction=reduction,
    ).numpy()

    assert_close(actual, expected)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("shape", [
    (5,),
    (3, 4),
    (2, 3, 4),
    (2, 3, 4, 5),
])
def test_cross_entropy_backward(shape, reduction):
    rng = np.random.default_rng(42)

    num_classes = shape[-1]
    target_shape = shape[:-1]

    logits_data = rng.standard_normal(shape)
    targets = Tensor(rng.integers(
        0, num_classes, size=target_shape
    ))

    logits = Tensor(logits_data, requires_grad=True)

    loss = cross_entropy_loss(
        logits,
        targets,
        reduction=reduction,
    )
    loss.backward()

    actual_grad = logits.grad.numpy()

    t_logits = torch.tensor(
        logits_data, dtype=DTYPE, requires_grad=True
    )
    t_targets = torch.tensor(targets.numpy(), dtype=torch.long)

    if len(shape) > 2:
        permutation = (
            0,
            len(shape) - 1,
            *range(1, len(shape) - 1),
        )
        t_logits_permuted = t_logits.permute(*permutation)
    else:
        t_logits_permuted = t_logits

    t_loss = F.cross_entropy(
        t_logits_permuted,
        t_targets,
        reduction=reduction,
    )
    t_loss.backward()

    expected_grad = t_logits.grad


    assert_close(actual_grad, expected_grad.numpy())