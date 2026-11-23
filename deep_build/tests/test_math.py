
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

OPERATIONS = ["exp", "log", "sin", "cos", "tan"]


def make_data(shape, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=shape).astype(np.float64)


def custom_op(x, op):
    return getattr(x, op)()


def torch_op(x, op):
    return getattr(torch, op)(x)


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


# ============================================================
# 1. Forward correctness
# ============================================================

@pytest.mark.parametrize("op", OPERATIONS)
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (1,),
        (5,),
        (2, 3),
        (3, 4),
        (2, 3, 4),
        (2, 3, 4, 2),
    ],
)
def test_forward(op, shape):
    data = make_data(shape)

    # log requires strictly positive inputs.
    if op == "log":
        data = np.abs(data) + 0.1

    # Keep tan away from its singularities.
    if op == "tan":
        data = np.clip(data, -1.3, 1.3)

    x = Tensor(data)
    tx = torch.tensor(data)

    actual = custom_op(x, op)
    expected = torch_op(tx, op)

    assert_forward(actual, expected)


# ============================================================
# 2. Backward correctness against PyTorch
# ============================================================

@pytest.mark.parametrize("op", OPERATIONS)
@pytest.mark.parametrize(
    "shape",
    [
        (),
        (1,),
        (5,),
        (2, 3),
        (3, 4),
        (2, 3, 4),
    ],
)
def test_backward(op, shape):
    data = make_data(shape, seed=123)

    if op == "log":
        data = np.abs(data) + 0.5

    if op == "tan":
        data = np.clip(data, -1.2, 1.2)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_op(x, op)
    expected = torch_op(tx, op)

    assert_forward(actual, expected)

    # Non-uniform upstream gradient.
    rng = np.random.default_rng(100)
    upstream = rng.normal(size=actual.data.shape)

    loss = (actual * Tensor(upstream)).sum()
    torch_loss = (expected * torch.tensor(upstream)).sum()

    loss.backward()
    torch_loss.backward()

    assert_gradient(x, tx)


# ============================================================
# 3. Numerical gradient checking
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


@pytest.mark.parametrize("op", OPERATIONS)
@pytest.mark.parametrize(
    "shape",
    [
        (4,),
        (2, 3),
        (2, 3, 4),
    ],
)
def test_numerical_gradient(op, shape):
    data = make_data(shape, seed=77)

    if op == "log":
        data = np.abs(data) + 0.5

    if op == "tan":
        data = np.clip(data, -1.2, 1.2)

    x = Tensor(data, requires_grad=True)

    actual = custom_op(x, op)

    rng = np.random.default_rng(99)
    upstream = rng.normal(size=actual.data.shape)

    loss = (actual * Tensor(upstream)).sum()
    loss.backward()

    def objective(values):
        result = getattr(np, op)(values)
        return np.sum(result * upstream)

    expected_grad = numerical_gradient(objective, data)

    np.testing.assert_allclose(
        x.grad.data,
        expected_grad,
        rtol=2e-5,
        atol=2e-6,
    )


# ============================================================
# 4. Special numerical ranges
# ============================================================

@pytest.mark.parametrize(
    "data",
    [
        np.array([-10.0, -5.0, 0.0, 5.0, 10.0]),
        np.array([-20.0, -15.0, 15.0, 20.0]),
        np.array([1e-8, 1e-5, 1e-2]),
    ],
)
def test_exp_numerical_ranges(data):
    x = Tensor(data)
    tx = torch.tensor(data)

    assert_forward(x.exp(), torch.exp(tx))


@pytest.mark.parametrize(
    "data",
    [
        np.array([1e-10, 1e-5, 0.1, 1.0, 10.0]),
        np.array([0.01, 0.1, 0.5, 2.0, 100.0]),
    ],
)
def test_log_numerical_ranges(data):
    x = Tensor(data)
    tx = torch.tensor(data)

    assert_forward(x.log(), torch.log(tx))


def test_trigonometric_negative_values():
    data = np.array([
        -3.0, -2.0, -1.0, -0.5,
        0.0, 0.5, 1.0, 2.0, 3.0
    ])

    x = Tensor(data)
    tx = torch.tensor(data)

    for op in ["sin", "cos", "tan"]:
        assert_forward(custom_op(x, op), torch_op(tx, op))


def test_tan_near_singularities():
    # Close to pi/2, but not exactly at the singularity.
    data = np.array([
        1.4,
        1.45,
        1.5,
        -1.4,
        -1.45,
        -1.5,
    ])

    x = Tensor(data)
    tx = torch.tensor(data)

    assert_forward(x.tan(), torch.tan(tx))


# ============================================================
# 5. Gradient accumulation
# ============================================================

@pytest.mark.parametrize("op", OPERATIONS)
def test_gradient_accumulation(op):
    data = make_data((3, 4), seed=88)

    if op == "log":
        data = np.abs(data) + 0.5

    if op == "tan":
        data = np.clip(data, -1.2, 1.2)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_op(x, op) + custom_op(x, op)

    expected = (
        torch_op(tx, op) + torch_op(tx, op)
    )

    actual.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 6. Shared computational graphs
# ============================================================

def test_multiple_math_operations_shared_input():
    data = make_data((3, 4), seed=91)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = x.sin() + x.cos() + x.exp()

    expected = (
        torch.sin(tx) + torch.cos(tx) + torch.exp(tx)
    )

    actual.sum().backward()
    expected.sum().backward()

    assert_forward(actual, expected)
    assert_gradient(x, tx)


def test_multiple_math_operations_with_nonuniform_gradient():
    data = make_data((3, 4), seed=92)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = x.sin() * x.cos() + x.exp()

    expected = (
        torch.sin(tx) * torch.cos(tx) + torch.exp(tx)
    )

    rng = np.random.default_rng(123)
    upstream = rng.normal(size=data.shape)

    (actual * Tensor(upstream)).sum().backward()
    (expected * torch.tensor(upstream)).sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 7. Composite graphs with arithmetic
# ============================================================

@pytest.mark.parametrize("op", OPERATIONS)
def test_math_after_arithmetic(op):
    data = make_data((3, 4), seed=111)

    if op == "log":
        data = np.abs(data) + 1.0

    if op == "tan":
        data = np.clip(data, -1.0, 1.0)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_op(x * 2.0 + 3.0, op).sum()

    expected = torch_op(tx * 2.0 + 3.0, op).sum()

    actual.backward()
    expected.backward()

    assert_forward(actual, expected)
    assert_gradient(x, tx)


@pytest.mark.parametrize("op", OPERATIONS)
def test_math_before_reduction(op):
    data = make_data((2, 3, 4), seed=222)

    if op == "log":
        data = np.abs(data) + 0.5

    if op == "tan":
        data = np.clip(data, -1.0, 1.0)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_op(x, op).mean(dim=1)
    expected = torch_op(tx, op).mean(dim=1)

    actual.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 8. Gradient finiteness
# ============================================================

@pytest.mark.parametrize("op", OPERATIONS)
def test_gradient_is_finite(op):
    data = make_data((3, 4), seed=333)

    if op == "log":
        data = np.abs(data) + 0.5

    if op == "tan":
        data = np.clip(data, -1.0, 1.0)

    x = Tensor(data, requires_grad=True)

    actual = custom_op(x, op)
    actual.sum().backward()

    assert x.grad is not None
    assert np.all(np.isfinite(x.grad.data))


# ============================================================
# 9. Identity and special values
# ============================================================

def test_sin_zero():
    x = Tensor([0.0, 0.0, 0.0])

    np.testing.assert_allclose(
        x.sin().data,
        [0.0, 0.0, 0.0],
        atol=ATOL,
    )


def test_cos_zero():
    x = Tensor([0.0, 0.0, 0.0])

    np.testing.assert_allclose(
        x.cos().data,
        [1.0, 1.0, 1.0],
        atol=ATOL,
    )


def test_exp_zero():
    x = Tensor([0.0])

    np.testing.assert_allclose(
        x.exp().data,
        [1.0],
        atol=ATOL,
    )


def test_log_one():
    x = Tensor([1.0])

    np.testing.assert_allclose(
        x.log().data,
        [0.0],
        atol=ATOL,
    )


def test_tan_zero():
    x = Tensor([0.0])

    np.testing.assert_allclose(
        x.tan().data,
        [0.0],
        atol=ATOL,
    )


# ============================================================
# 10. Randomized tests
# ============================================================

@pytest.mark.parametrize("op", OPERATIONS)
@pytest.mark.parametrize("seed", range(10))
def test_randomized_forward_and_backward(op, seed):
    data = make_data((3, 4, 5), seed=seed)

    if op == "log":
        data = np.abs(data) + 0.5

    if op == "tan":
        data = np.clip(data, -1.0, 1.0)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    actual = custom_op(x, op)
    expected = torch_op(tx, op)

    assert_forward(actual, expected)

    actual.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)
