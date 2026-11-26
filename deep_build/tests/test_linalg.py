
import numpy as np
import pytest
import torch

from deep_build.tensor import Tensor


# ============================================================
# Helpers
# ============================================================

def assert_close(actual, expected, atol=1e-8, rtol=1e-6):
    np.testing.assert_allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    )


def check_matmul(a_data, b_data, weights=None):
    """
    Compare custom 2D+ MatMul against PyTorch.

    Checks:
        - Forward output
        - Gradient w.r.t. left operand
        - Gradient w.r.t. right operand

    All backward calls use scalar losses.
    """

    assert np.ndim(a_data) >= 2
    assert np.ndim(b_data) >= 2

    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)

    out = a @ b

    ta = torch.tensor(
        a_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tb = torch.tensor(
        b_data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tout = torch.matmul(ta, tb)

    # Forward
    assert_close(out.data, tout.detach().numpy())

    # Backward
    if out.data.ndim == 0:
        out.backward()
        tout.backward()
    else:
        if weights is None:
            rng = np.random.default_rng(42)
            weights = rng.normal(size=out.data.shape)

        w = Tensor(weights)
        tw = torch.tensor(weights, dtype=torch.float64)

        (out * w).sum().backward()
        (tout * tw).sum().backward()

    assert_close(a.grad.data, ta.grad.numpy())
    assert_close(b.grad.data, tb.grad.numpy())


# ============================================================
# 1. BASIC 2D MATRIX MULTIPLICATION
# ============================================================

def test_matrix_matrix():
    a = np.random.randn(3, 4)
    b = np.random.randn(4, 5)

    check_matmul(a, b)


def test_square_matrix_multiplication():
    a = np.random.randn(4, 4)
    b = np.random.randn(4, 4)

    check_matmul(a, b)


def test_non_square_matrix_multiplication():
    a = np.random.randn(2, 7)
    b = np.random.randn(7, 3)

    check_matmul(a, b)


def test_large_matrix_multiplication():
    a = np.random.randn(64, 128)
    b = np.random.randn(128, 96)

    check_matmul(a, b)


def test_matrix_with_single_inner_dimension():
    a = np.random.randn(5, 1)
    b = np.random.randn(1, 7)

    check_matmul(a, b)


def test_matrix_with_single_row():
    a = np.random.randn(1, 5)
    b = np.random.randn(5, 3)

    check_matmul(a, b)


def test_matrix_with_single_column():
    a = np.random.randn(4, 5)
    b = np.random.randn(5, 1)

    check_matmul(a, b)


# ============================================================
# 2. BATCHED MATRIX MULTIPLICATION
# ============================================================

def test_batched_matrix_multiplication():
    a = np.random.randn(3, 4, 5)
    b = np.random.randn(3, 5, 6)

    check_matmul(a, b)


def test_batched_matrix_different_batch_size():
    a = np.random.randn(5, 2, 3)
    b = np.random.randn(5, 3, 4)

    check_matmul(a, b)


def test_batched_matrix_single_batch():
    a = np.random.randn(1, 3, 4)
    b = np.random.randn(1, 4, 5)

    check_matmul(a, b)


def test_four_dimensional_matmul():
    a = np.random.randn(2, 3, 4, 5)
    b = np.random.randn(2, 3, 5, 6)

    check_matmul(a, b)


def test_five_dimensional_matmul():
    a = np.random.randn(2, 1, 3, 4, 5)
    b = np.random.randn(2, 1, 3, 5, 6)

    check_matmul(a, b)


# ============================================================
# 3. BATCH BROADCASTING
# ============================================================

def test_broadcast_left_batch():
    a = np.random.randn(1, 3, 4)
    b = np.random.randn(5, 4, 6)

    check_matmul(a, b)


def test_broadcast_right_batch():
    a = np.random.randn(5, 3, 4)
    b = np.random.randn(1, 4, 6)

    check_matmul(a, b)


def test_matrix_with_batched_matrix():
    a = np.random.randn(3, 4)
    b = np.random.randn(5, 4, 6)

    check_matmul(a, b)


def test_batched_matrix_with_matrix():
    a = np.random.randn(5, 3, 4)
    b = np.random.randn(4, 6)

    check_matmul(a, b)


def test_multiple_batch_dimensions():
    a = np.random.randn(2, 1, 3, 4)
    b = np.random.randn(1, 5, 4, 6)

    check_matmul(a, b)


def test_multiple_batch_dimensions_complex():
    a = np.random.randn(2, 1, 3, 4, 5)
    b = np.random.randn(1, 6, 1, 5, 7)

    check_matmul(a, b)


# ============================================================
# 4. NONUNIFORM UPSTREAM GRADIENTS
# ============================================================

def test_nonuniform_gradient_2d():
    a = np.random.randn(3, 4)
    b = np.random.randn(4, 5)

    weights = np.random.randn(3, 5)

    check_matmul(a, b, weights)


def test_nonuniform_gradient_batched():
    a = np.random.randn(2, 3, 4)
    b = np.random.randn(2, 4, 5)

    weights = np.random.randn(2, 3, 5)

    check_matmul(a, b, weights)


def test_nonuniform_gradient_broadcasted():
    a = np.random.randn(1, 3, 4)
    b = np.random.randn(5, 4, 6)

    weights = np.random.randn(5, 3, 6)

    check_matmul(a, b, weights)


# ============================================================
# 5. EXPLICIT GRADIENT FORMULAS
# ============================================================

def test_2d_gradient_formula():
    a_data = np.random.randn(3, 4)
    b_data = np.random.randn(4, 5)
    weights = np.random.randn(3, 5)

    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)

    loss = ((a @ b) * Tensor(weights)).sum()
    loss.backward()

    expected_a_grad = weights @ b_data.T
    expected_b_grad = a_data.T @ weights

    assert_close(a.grad.data, expected_a_grad)
    assert_close(b.grad.data, expected_b_grad)


def test_broadcast_gradient_reduction():
    a_data = np.random.randn(1, 3, 4)
    b_data = np.random.randn(5, 4, 6)
    weights = np.random.randn(5, 3, 6)

    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)

    loss = ((a @ b) * Tensor(weights)).sum()
    loss.backward()

    expected_a_grad = np.zeros_like(a_data)
    expected_b_grad = np.zeros_like(b_data)

    for i in range(5):
        expected_a_grad[0] += weights[i] @ b_data[i].T
        expected_b_grad[i] = a_data[0].T @ weights[i]

    assert_close(a.grad.data, expected_a_grad)
    assert_close(b.grad.data, expected_b_grad)


# ============================================================
# 6. GRADIENT ACCUMULATION
# ============================================================

def test_shared_left_operand():
    a = Tensor(np.random.randn(3, 4), requires_grad=True)

    b = Tensor(np.random.randn(4, 5), requires_grad=True)
    c = Tensor(np.random.randn(4, 6), requires_grad=True)

    loss = (a @ b).sum() + (a @ c).sum()
    loss.backward()

    expected = (
        np.ones((3, 5)) @ b.data.T
        + np.ones((3, 6)) @ c.data.T
    )

    assert_close(a.grad.data, expected)


def test_shared_right_operand():
    a = Tensor(np.random.randn(3, 4), requires_grad=True)
    b = Tensor(np.random.randn(5, 4), requires_grad=True)

    c = Tensor(np.random.randn(4, 6), requires_grad=True)

    loss = (a @ c).sum() + (b @ c).sum()
    loss.backward()

    expected = (
        a.data.T @ np.ones((3, 6))
        + b.data.T @ np.ones((5, 6))
    )

    assert_close(c.grad.data, expected)


def test_same_tensor_both_operands():
    data = np.random.randn(4, 4)

    x = Tensor(data, requires_grad=True)

    loss = (x @ x).sum()
    loss.backward()

    expected = np.ones((4, 4)) @ data.T
    expected += data.T @ np.ones((4, 4))

    assert_close(x.grad.data, expected)


# ============================================================
# 7. FINITE DIFFERENCE GRADIENT CHECK
# ============================================================

def numerical_gradient(function, data, eps=1e-6):
    grad = np.zeros_like(data)

    for index in np.ndindex(data.shape):
        original = data[index]

        data[index] = original + eps
        positive = function(data)

        data[index] = original - eps
        negative = function(data)

        data[index] = original

        grad[index] = (positive - negative) / (2 * eps)

    return grad


def test_finite_difference_gradient():
    rng = np.random.default_rng(123)

    a_data = rng.normal(size=(2, 3))
    b_data = rng.normal(size=(3, 4))
    weights = rng.normal(size=(2, 4))

    a = Tensor(a_data.copy(), requires_grad=True)
    b = Tensor(b_data.copy(), requires_grad=True)

    loss = ((a @ b) * Tensor(weights)).sum()
    loss.backward()

    expected_a = numerical_gradient(
        lambda value: np.sum((value @ b_data) * weights),
        a_data.copy(),
    )

    expected_b = numerical_gradient(
        lambda value: np.sum((a_data @ value) * weights),
        b_data.copy(),
    )

    assert_close(a.grad.data, expected_a, atol=1e-6)
    assert_close(b.grad.data, expected_b, atol=1e-6)


# ============================================================
# 8. RANDOMIZED STRESS TESTS
# ============================================================

def test_randomized_2d_matmul():
    rng = np.random.default_rng(42)

    for _ in range(50):
        m = rng.integers(1, 10)
        n = rng.integers(1, 10)
        p = rng.integers(1, 10)

        a = rng.normal(size=(m, n))
        b = rng.normal(size=(n, p))

        check_matmul(a, b)


def test_randomized_batched_matmul():
    rng = np.random.default_rng(42)

    for _ in range(30):
        batch = rng.integers(1, 5)
        m = rng.integers(1, 8)
        n = rng.integers(1, 8)
        p = rng.integers(1, 8)

        a = rng.normal(size=(batch, m, n))
        b = rng.normal(size=(batch, n, p))

        check_matmul(a, b)


def test_randomized_broadcasted_matmul():
    rng = np.random.default_rng(42)

    for _ in range(30):
        batch = rng.integers(2, 6)
        m = rng.integers(1, 8)
        n = rng.integers(1, 8)
        p = rng.integers(1, 8)

        a = rng.normal(size=(1, m, n))
        b = rng.normal(size=(batch, n, p))

        check_matmul(a, b)


# ============================================================
# 9. INVALID DIMENSIONS
# ============================================================

@pytest.mark.parametrize("a_shape, b_shape", [
    ((5,), (5,)),
    ((3, 4), (4,)),
    ((4,), (4, 5)),
    ((2, 3, 4), (4,)),
])
def test_rejects_1d_operands(a_shape, b_shape):
    a = Tensor(np.random.randn(*a_shape))
    b = Tensor(np.random.randn(*b_shape))

    with pytest.raises(ValueError):
        _ = a @ b


@pytest.mark.parametrize("a_shape, b_shape", [
    ((3, 4), (3, 5)),
    ((2, 3), (4, 5)),
    ((2, 3, 4), (2, 5, 6)),
])
def test_invalid_inner_dimensions(a_shape, b_shape):
    a = Tensor(np.random.randn(*a_shape))
    b = Tensor(np.random.randn(*b_shape))

    with pytest.raises(ValueError):
        _ = a @ b


def test_invalid_batch_broadcasting():
    a = Tensor(np.random.randn(2, 3, 4))
    b = Tensor(np.random.randn(5, 4, 6))

    with pytest.raises(ValueError):
        _ = a @ b


def test_invalid_multiple_batch_broadcasting():
    a = Tensor(np.random.randn(2, 3, 4, 5))
    b = Tensor(np.random.randn(3, 2, 5, 6))

    with pytest.raises(ValueError):
        _ = a @ b
