
import numpy as np
import pytest
import torch

from deep_build.tensor import Tensor


# ============================================================
# Helpers
# ============================================================

def assert_close(actual, expected, rtol=1e-7, atol=1e-9):
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=rtol,
        atol=atol,
    )


def extract_indices(indices):
    return (
        indices.data
        if isinstance(indices, Tensor)
        else np.asarray(indices)
    )


def numerical_gradient(fn, x, eps=1e-6):
    grad = np.zeros_like(x, dtype=np.float64)

    for i in range(x.size):
        x_plus = x.copy()
        x_minus = x.copy()

        x_plus.flat[i] += eps
        x_minus.flat[i] -= eps

        grad.flat[i] = (
            fn(x_plus) - fn(x_minus)
        ) / (2 * eps)

    return grad


# ============================================================
# 1. Repeated Tensor References
# ============================================================

@pytest.mark.parametrize(
    "expression",
    [
        lambda x: x + x,
        lambda x: x * x,
        lambda x: x ** 3,
        lambda x: (x + x) * (x + x),
        lambda x: x * x + x * x,
        lambda x: (x * x) + (x * x) + (x * x),
    ],
)
def test_repeated_tensor_references(expression):
    x_data = np.array([1.2, 2.3, 3.4])

    x = Tensor(x_data, requires_grad=True)
    tx = torch.tensor(x_data, requires_grad=True)

    y = expression(x)
    ty = expression(tx)

    y.sum().backward()
    ty.sum().backward()

    assert_close(x.grad.data, tx.grad.numpy())


# ============================================================
# 2. Adversarial Broadcasting
# ============================================================

@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((3, 1, 5), (1, 4, 1)),
        ((2, 3, 1, 5), (1, 1, 4, 1)),
        ((1, 3, 1), (2, 1, 4)),
        ((5,), (2, 3, 5)),
        ((1, 1, 1), (3, 4, 5)),
        ((2, 1, 4), (1, 3, 1)),
    ],
)
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_adversarial_broadcasting(shape_a, shape_b, op):
    rng = np.random.default_rng(42)

    a_data = rng.uniform(1.5, 4.0, size=shape_a)
    b_data = rng.uniform(1.5, 4.0, size=shape_b)

    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)

    ta = torch.tensor(a_data, requires_grad=True)
    tb = torch.tensor(b_data, requires_grad=True)

    operations = {
        "add": lambda x, y: x + y,
        "sub": lambda x, y: x - y,
        "mul": lambda x, y: x * y,
        "div": lambda x, y: x / y,
    }

    out = operations[op](a, b)
    expected = operations[op](ta, tb)

    out.sum().backward()
    expected.sum().backward()

    assert_close(out.data, expected.detach().numpy())
    assert_close(a.grad.data, ta.grad.numpy())
    assert_close(b.grad.data, tb.grad.numpy())


# ============================================================
# 3. Complex Gradient Accumulation
# ============================================================

def test_complex_gradient_accumulation():
    x_data = np.array([0.7, 1.2, 2.1])

    x = Tensor(x_data, requires_grad=True)
    tx = torch.tensor(x_data, requires_grad=True)

    a = x * x
    b = x + x
    c = a * b

    d = x ** 3
    e = c + d

    f = e + (x * x) + (x + x)

    tf = (
        ((tx * tx) * (tx + tx))
        + tx ** 3
        + (tx * tx)
        + (tx + tx)
    )

    f.sum().backward()
    tf.sum().backward()

    assert_close(x.grad.data, tx.grad.numpy())


# ============================================================
# 4. Adversarial Sum and Mean Reductions
# ============================================================

@pytest.mark.parametrize(
    "shape, dim, keepdims",
    [
        ((2, 3, 4), -1, False),
        ((2, 3, 4), -2, True),
        ((2, 3, 4), -3, False),
        ((1, 3, 1, 4), 0, True),
        ((1, 3, 1, 4), 2, False),
        ((1, 3, 1, 4), -1, True),
        ((2, 1, 3), 1, False),
        ((2, 1, 3), 1, True),
    ],
)
@pytest.mark.parametrize("op", ["sum", "mean"])
def test_adversarial_reductions(shape, dim, keepdims, op):
    rng = np.random.default_rng(123)
    data = rng.uniform(-3, 3, size=shape)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    if op == "sum":
        out = x.sum(dim=dim, keepdims=keepdims)
        expected = tx.sum(dim=dim, keepdim=keepdims)
    else:
        out = x.mean(dim=dim, keepdims=keepdims)
        expected = tx.mean(dim=dim, keepdim=keepdims)

    out.sum().backward()
    expected.sum().backward()

    assert_close(out.data, expected.detach().numpy())
    assert_close(x.grad.data, tx.grad.numpy())


# ============================================================
# 5. Adversarial Min and Max
# ============================================================

@pytest.mark.parametrize("op", ["min", "max"])
@pytest.mark.parametrize("dim", [0, 1, -1, -2])
@pytest.mark.parametrize("keepdims", [True, False])
def test_adversarial_min_max(op, dim, keepdims):
    data = np.array([
        [5., 2., 7., 2.],
        [5., 9., 1., 8.],
        [3., 2., 1., 8.],
    ])

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    if op == "min":
        values, indices = x.min(dim=dim, keepdims=keepdims)
        expected_values, expected_indices = torch.min(
            tx, dim=dim, keepdim=keepdims
        )
    else:
        values, indices = x.max(dim=dim, keepdims=keepdims)
        expected_values, expected_indices = torch.max(
            tx, dim=dim, keepdim=keepdims
        )

    values.sum().backward()
    expected_values.sum().backward()

    assert_close(
        values.data,
        expected_values.detach().numpy(),
    )

    actual_indices = extract_indices(indices)

    expected_index_data = expected_indices.detach().numpy()

    # Your API always returns indices with keepdims=True.
    if not keepdims:
        expected_index_data = np.expand_dims(
            expected_index_data,
            axis=dim,
        )

    np.testing.assert_array_equal(
        actual_indices,
        expected_index_data,
    )

    assert_close(
        x.grad.data,
        tx.grad.numpy(),
    )


# ============================================================
# 7. Modulo Gradient
# ============================================================

def test_modulo_gradient_adversarial():
    a_data = np.array([5.3, 7.8, 9.4, 11.7])
    b_data = np.array([2.1, 3.2, 2.7, 4.3])

    a = Tensor(a_data, requires_grad=True)
    b = Tensor(b_data, requires_grad=True)

    ta = torch.tensor(a_data, requires_grad=True)
    tb = torch.tensor(b_data, requires_grad=True)

    out = a % b
    expected = ta % tb

    out.sum().backward()
    expected.sum().backward()

    assert_close(out.data, expected.detach().numpy())
    assert_close(a.grad.data, ta.grad.numpy())
    assert_close(b.grad.data, tb.grad.numpy())


# ============================================================
# 8. Finite Difference Gradient Checking
# ============================================================

@pytest.mark.parametrize(
    "op",
    ["mul", "div", "pow", "mod"],
)
def test_finite_difference_gradients(op):
    x_data = np.array([1.3, 2.2, 3.7])

    def calculate(x_array):
        x = Tensor(x_array, requires_grad=True)

        if op == "mul":
            y = x * 2.7
        elif op == "div":
            y = x / 2.7
        elif op == "pow":
            y = x ** 2.3
        else:
            y = x % 2.7

        y.sum().backward()

        return y.data.sum(), x.grad.data.copy()

    _, analytical = calculate(x_data)

    numerical = numerical_gradient(
        lambda arr: calculate(arr)[0],
        x_data,
    )

    assert_close(
        analytical,
        numerical,
        rtol=1e-5,
        atol=1e-6,
    )
