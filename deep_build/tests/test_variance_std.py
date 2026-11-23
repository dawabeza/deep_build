
import numpy as np
import pytest
import torch

from deep_build.tensor import Tensor


# ============================================================
# Configuration
# ============================================================

torch.set_default_dtype(torch.float64)

RTOL = 1e-7
ATOL = 1e-8


def make_data(shape, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=shape).astype(np.float64)


def assert_forward(actual, expected):
    np.testing.assert_allclose(
        actual.data,
        expected.detach().cpu().numpy(),
        rtol=RTOL,
        atol=ATOL,
    )


def assert_gradient(actual, expected):
    assert actual.grad is not None

    np.testing.assert_allclose(
        actual.grad.data,
        expected.grad.detach().cpu().numpy(),
        rtol=RTOL,
        atol=ATOL,
    )


def torch_reduction(x, op, dim, keepdims):
    if op == "var":
        return torch.var(
            x, dim=dim, correction=0, keepdim=keepdims
        )
    return torch.std(
        x, dim=dim, correction=0, keepdim=keepdims
    )


def custom_reduction(x, op, dim, keepdims):
    if op == "var":
        return x.var(dim=dim, keepdims=keepdims)
    return x.std(dim=dim, keepdims=keepdims)


# ============================================================
# 1. Forward correctness
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((5,), None),
        ((5,), 0),
        ((3, 4), None),
        ((3, 4), 0),
        ((3, 4), 1),
        ((3, 4), -1),
        ((3, 4), -2),
        ((2, 3, 4), None),
        ((2, 3, 4), 0),
        ((2, 3, 4), 1),
        ((2, 3, 4), 2),
        ((2, 3, 4), -1),
        ((2, 3, 4), -2),
        ((2, 3, 4), -3),
        ((2, 3, 4), (0, 2)),
        ((2, 3, 4), (1, 2)),
        ((2, 3, 4), (0, 1)),
        ((2, 3, 4), (-1, -3)),
    ],
)
@pytest.mark.parametrize("keepdims", [True, False])
def test_forward(op, shape, dim, keepdims):
    data = make_data(shape)

    x = Tensor(data)
    tx = torch.tensor(data)

    actual = custom_reduction(x, op, dim, keepdims)
    expected = torch_reduction(tx, op, dim, keepdims)

    assert_forward(actual, expected)


# ============================================================
# 2. Backward correctness against PyTorch
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((5,), None),
        ((5,), 0),
        ((3, 4), None),
        ((3, 4), 0),
        ((3, 4), 1),
        ((3, 4), -1),
        ((2, 3, 4), None),
        ((2, 3, 4), 0),
        ((2, 3, 4), 1),
        ((2, 3, 4), -1),
        ((2, 3, 4), (0, 2)),
        ((2, 3, 4), (1, 2)),
        ((2, 3, 4), (-1, -3)),
    ],
)
@pytest.mark.parametrize("keepdims", [True, False])
def test_backward(op, shape, dim, keepdims):
    data = make_data(shape, seed=123)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_reduction(x, op, dim, keepdims)
    expected = torch_reduction(tx, op, dim, keepdims)

    assert_forward(actual, expected)

    # Non-uniform upstream gradient.
    rng = np.random.default_rng(100)
    upstream = rng.normal(size=actual.data.shape)

    # Reduce to a scalar to initiate backward.
    loss = (actual * Tensor(upstream)).sum()
    torch_loss = (
        expected * torch.tensor(upstream)
    ).sum()

    loss.backward()
    torch_loss.backward()

    assert_gradient(x, tx)


# ============================================================
# 3. Global reductions
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize("shape", [
    (3,),
    (2, 3),
    (2, 3, 4),
    (2, 3, 4, 2),
])
def test_global_reduction_backward(op, shape):
    data = make_data(shape, seed=55)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_reduction(x, op, None, False)
    expected = torch_reduction(tx, op, None, False)

    actual.backward()
    expected.backward()

    assert_forward(actual, expected)
    assert_gradient(x, tx)


# ============================================================
# 4. Numerical gradient checking
# ============================================================

def numerical_gradient(function, data, eps=1e-6):
    grad = np.zeros_like(data)

    for index in np.ndindex(data.shape):
        plus = data.copy()
        minus = data.copy()

        plus[index] += eps
        minus[index] -= eps

        grad[index] = (
            function(plus) - function(minus)
        ) / (2 * eps)

    return grad


@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize(
    "shape,dim,keepdims",
    [
        ((4,), None, False),
        ((3, 4), 0, False),
        ((3, 4), 1, True),
        ((2, 3, 4), (0, 2), False),
        ((2, 3, 4), (1, 2), True),
    ],
)
def test_numerical_gradient(op, shape, dim, keepdims):
    data = make_data(shape, seed=77)

    x = Tensor(data, requires_grad=True)

    actual = custom_reduction(x, op, dim, keepdims)

    rng = np.random.default_rng(99)
    upstream = rng.normal(size=actual.data.shape)

    loss = (actual * Tensor(upstream)).sum()
    loss.backward()

    def objective(values):
        if op == "var":
            result = np.var(
                values, axis=dim, keepdims=keepdims
            )
        else:
            result = np.std(
                values, axis=dim, keepdims=keepdims
            )

        return np.sum(result * upstream)

    expected_grad = numerical_gradient(objective, data)

    np.testing.assert_allclose(
        x.grad.data,
        expected_grad,
        rtol=2e-5,
        atol=2e-6,
    )


# ============================================================
# 5. Gradient accumulation
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
def test_gradient_accumulation(op):
    data = make_data((3, 4), seed=88)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    if op == "var":
        actual = x.var(dim=1).sum() + x.var(dim=0).sum()
        expected = (
            torch.var(tx, dim=1, correction=0).sum()
            + torch.var(tx, dim=0, correction=0).sum()
        )
    else:
        actual = x.std(dim=1).sum() + x.std(dim=0).sum()
        expected = (
            torch.std(tx, dim=1, correction=0).sum()
            + torch.std(tx, dim=0, correction=0).sum()
        )

    actual.backward()
    expected.backward()

    assert_gradient(x, tx)


def test_var_and_std_shared_gradient_accumulation():
    data = make_data((3, 4), seed=91)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = x.var() + x.std()

    expected = (
        torch.var(tx, correction=0)
        + torch.std(tx, correction=0)
    )

    actual.backward()
    expected.backward()

    assert_gradient(x, tx)


# ============================================================
# 6. Composite computational graphs
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
def test_reduction_after_arithmetic(op):
    data = make_data((3, 4), seed=111)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    # Arithmetic before reduction.
    transformed = (x * 2.0 + 3.0) ** 2
    torch_transformed = (tx * 2.0 + 3.0) ** 2

    actual = custom_reduction(
        transformed, op, dim=1, keepdims=False
    ).sum()

    expected = torch_reduction(
        torch_transformed, op, 1, False
    ).sum()

    actual.backward()
    expected.backward()

    assert_forward(actual, expected)
    assert_gradient(x, tx)


@pytest.mark.parametrize("op", ["var", "std"])
def test_arithmetic_after_reduction(op):
    data = make_data((2, 3, 4), seed=222)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_reduction(
        x, op, dim=1, keepdims=True
    )

    expected = torch_reduction(tx, op, 1, True)

    # Broadcasting after reduction.
    actual = (actual * 3.0 + 2.0).sum()
    expected = (expected * 3.0 + 2.0).sum()

    actual.backward()
    expected.backward()

    assert_gradient(x, tx)


# ============================================================
# 7. Edge cases
# ============================================================

def test_variance_constant_input_forward():
    data = np.full((3, 4), 5.0)

    x = Tensor(data)
    actual = x.var()

    np.testing.assert_allclose(actual.data, 0.0)


def test_std_constant_input_forward():
    data = np.full((3, 4), 5.0)

    x = Tensor(data)
    actual = x.std()

    np.testing.assert_allclose(actual.data, 0.0)


def test_variance_constant_input_backward():
    data = np.full((3, 4), 5.0)

    x = Tensor(data, requires_grad=True)

    x.var().backward()

    np.testing.assert_allclose(
        x.grad.data,
        np.zeros_like(data),
        atol=ATOL,
    )


@pytest.mark.parametrize("op", ["var", "std"])
def test_single_element_forward(op):
    data = np.array([7.0])

    x = Tensor(data)
    actual = custom_reduction(x, op, None, False)

    np.testing.assert_allclose(actual.data, 0.0)


def test_single_element_variance_backward():
    x = Tensor([7.0], requires_grad=True)

    x.var().backward()

    np.testing.assert_allclose(x.grad.data, [0.0])


# ============================================================
# 8. Gradient shape and finiteness
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize(
    "dim,keepdims",
    [
        (None, False),
        (None, True),
        (0, False),
        (0, True),
        (1, False),
        (1, True),
        ((0, 2), False),
        ((0, 2), True),
    ],
)
def test_gradient_shape_and_finiteness(op, dim, keepdims):
    data = make_data((2, 3, 4), seed=333)

    x = Tensor(data, requires_grad=True)

    actual = custom_reduction(x, op, dim, keepdims)

    actual.sum().backward()

    assert x.grad.data.shape == data.shape
    assert np.all(np.isfinite(x.grad.data))


# ============================================================
# 9. Different random inputs
# ============================================================

@pytest.mark.parametrize("op", ["var", "std"])
@pytest.mark.parametrize("seed", range(5))
def test_randomized_forward_and_backward(op, seed):
    data = make_data((3, 4, 5), seed=seed)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_reduction(
        x, op, dim=(0, 2), keepdims=True
    )

    expected = torch_reduction(
        tx, op, (0, 2), True
    )

    assert_forward(actual, expected)

    actual.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)
