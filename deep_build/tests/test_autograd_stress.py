
import numpy as np
import pytest
import torch

from deep_build.tensor import Tensor


torch.set_default_dtype(torch.float64)


# ============================================================
# Helpers
# ============================================================

def assert_forward(ours, expected):
    np.testing.assert_allclose(
        ours.data,
        expected.detach().cpu().numpy(),
        rtol=1e-7,
        atol=1e-8
    )


def assert_gradient(ours, expected):
    assert ours.grad is not None, "Our Tensor gradient is None"
    assert expected.grad is not None, "PyTorch gradient is None"

    np.testing.assert_allclose(
        ours.grad.data,
        expected.grad.detach().cpu().numpy(),
        rtol=1e-7,
        atol=1e-8
    )


def assert_indices(actual, expected):
    actual = (
        actual.data if isinstance(actual, Tensor)
        else np.asarray(actual)
    )

    np.testing.assert_array_equal(
        actual,
        expected.detach().cpu().numpy()
    )


def make_data(rng, shape, positive=False):
    data = rng.normal(size=shape)

    if positive:
        data = rng.uniform(1.5, 5.0, size=shape)

    return data


# ============================================================
# 1. Binary arithmetic
# ============================================================

@pytest.mark.parametrize(
    "operation",
    ["add", "sub", "mul", "div", "mod", "pow"]
)
@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (2,),
        (5,),
        (2, 3),
        (3, 4),
        (2, 3, 4),
        (2, 2, 3, 4),
    ]
)
def test_binary_arithmetic(operation, shape):

    rng = np.random.default_rng(42)

    a = make_data(rng, shape, positive=True)
    b = make_data(rng, shape, positive=True)

    x = Tensor(a, requires_grad=True)
    y = Tensor(b, requires_grad=True)

    tx = torch.tensor(a, requires_grad=True)
    ty = torch.tensor(b, requires_grad=True)

    if operation == "add":
        ours, expected = x + y, tx + ty

    elif operation == "sub":
        ours, expected = x - y, tx - ty

    elif operation == "mul":
        ours, expected = x * y, tx * ty

    elif operation == "div":
        ours, expected = x / y, tx / ty

    elif operation == "mod":
        ours, expected = x % y, tx % ty

    else:
        # Scalar exponent
        ours, expected = x ** 2.5, tx ** 2.5

    assert_forward(ours, expected)

    ours.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)

    if operation != "pow":
        assert_gradient(y, ty)


# ============================================================
# 2. Unary arithmetic
# ============================================================

@pytest.mark.parametrize("operation", ["neg", "abs"])
@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (5,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
    ]
)
def test_unary_arithmetic(operation, shape):

    rng = np.random.default_rng(123)

    data = rng.normal(size=shape)

    # Avoid abs nondifferentiability at zero.
    data[np.abs(data) < 0.1] += 0.5

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    if operation == "neg":
        ours, expected = -x, -tx
    else:
        ours, expected = x.abs(), torch.abs(tx)

    assert_forward(ours, expected)

    ours.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 3. Scalar and reverse arithmetic
# ============================================================

@pytest.mark.parametrize(
    "operation",
    [
        "add",
        "sub",
        "mul",
        "div",
        "reverse_sub",
        "reverse_div",
    ]
)
@pytest.mark.parametrize(
    "shape",
    [
        (1,),
        (5,),
        (2, 3),
        (2, 3, 4),
        (2, 2, 3, 4),
    ]
)
def test_scalar_arithmetic(operation, shape):

    rng = np.random.default_rng(123)

    data = make_data(rng, shape, positive=True)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    if operation == "add":
        ours, expected = x + 3.5, tx + 3.5

    elif operation == "sub":
        ours, expected = x - 3.5, tx - 3.5

    elif operation == "mul":
        ours, expected = x * 3.5, tx * 3.5

    elif operation == "div":
        ours, expected = x / 3.5, tx / 3.5

    elif operation == "reverse_sub":
        ours, expected = 3.5 - x, 3.5 - tx

    else:
        ours, expected = 3.5 / x, 3.5 / tx

    assert_forward(ours, expected)

    ours.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 4. Arithmetic broadcasting
# ============================================================

@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((2, 3), (1, 3)),
        ((2, 3), (2, 1)),
        ((2, 3), (1, 1)),
        ((2, 3), ()),
        ((2, 3, 4), (4,)),
        ((2, 3, 4), (1, 3, 1)),
        ((2, 3, 4), (2, 1, 1)),
        ((2, 3, 4), (1, 1, 4)),
        ((2, 3, 4), (1, 1, 1)),
        ((2, 3, 4, 5), (5,)),
        ((2, 3, 4, 5), (4, 5)),
        ((2, 3, 4, 5), (3, 1, 5)),
        ((2, 3, 4, 5), (1, 3, 1, 5)),
        ((1,), (2, 3, 4)),
        ((1, 1, 1), (2, 3, 4)),
    ]
)
@pytest.mark.parametrize(
    "operation", ["add", "sub", "mul", "div"]
)
def test_broadcasting(shape_a, shape_b, operation):

    rng = np.random.default_rng(456)

    a = make_data(rng, shape_a, positive=True)
    b = make_data(rng, shape_b, positive=True)

    x = Tensor(a, requires_grad=True)
    y = Tensor(b, requires_grad=True)

    tx = torch.tensor(a, requires_grad=True)
    ty = torch.tensor(b, requires_grad=True)

    if operation == "add":
        ours, expected = x + y, tx + ty

    elif operation == "sub":
        ours, expected = x - y, tx - ty

    elif operation == "mul":
        ours, expected = x * y, tx * ty

    else:
        ours, expected = x / y, tx / ty

    assert_forward(ours, expected)

    ours.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)
    assert_gradient(y, ty)


# ============================================================
# 5. Sum and Mean
# ============================================================

REDUCTION_CASES = [
    ((5,), None, False),
    ((5,), 0, False),

    ((2, 3), None, False),
    ((2, 3), None, True),
    ((2, 3), 0, False),
    ((2, 3), 1, False),
    ((2, 3), -1, False),
    ((2, 3), -2, False),
    ((2, 3), 0, True),
    ((2, 3), 1, True),

    ((2, 3, 4), None, False),
    ((2, 3, 4), None, True),
    ((2, 3, 4), 0, False),
    ((2, 3, 4), 1, False),
    ((2, 3, 4), 2, False),
    ((2, 3, 4), -1, False),
    ((2, 3, 4), -2, False),
    ((2, 3, 4), -3, False),
    ((2, 3, 4), 0, True),
    ((2, 3, 4), 1, True),
    ((2, 3, 4), 2, True),
    ((2, 3, 4), -1, True),

    ((2, 3, 4, 5), None, False),
    ((2, 3, 4, 5), 0, False),
    ((2, 3, 4, 5), 1, False),
    ((2, 3, 4, 5), 2, False),
    ((2, 3, 4, 5), 3, False),
    ((2, 3, 4, 5), -1, False),
    ((2, 3, 4, 5), -2, False),
    ((2, 3, 4, 5), -3, False),
    ((2, 3, 4, 5), -4, False),
    ((2, 3, 4, 5), (1, 2), False),
    ((2, 3, 4, 5), (0, 2), True),
    ((2, 3, 4, 5), (1, 3), True),
]


@pytest.mark.parametrize("operation", ["sum", "mean"])
@pytest.mark.parametrize(
    "shape, dim, keepdims", REDUCTION_CASES
)
def test_sum_mean(operation, shape, dim, keepdims):

    rng = np.random.default_rng(789)

    data = make_data(rng, shape)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    ours = getattr(x, operation)(
        dim=dim,
        keepdims=keepdims
    )

    expected = getattr(torch, operation)(
        tx,
        dim=dim,
        keepdim=keepdims
    )

    assert_forward(ours, expected)
    assert ours.data.shape == tuple(expected.shape)

    # Backward always starts from a scalar.
    ours.sum().backward()
    expected.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 6. Min and Max with indices
# ============================================================

MIN_MAX_CASES = [
    ((5,), 0, False),
    ((5,), 0, True),

    ((2, 3), 0, False),
    ((2, 3), 1, False),
    ((2, 3), -1, False),
    ((2, 3), -2, False),
    ((2, 3), 0, True),
    ((2, 3), 1, True),

    ((2, 3, 4), 0, False),
    ((2, 3, 4), 1, False),
    ((2, 3, 4), 2, False),
    ((2, 3, 4), -1, False),
    ((2, 3, 4), -2, False),
    ((2, 3, 4), -3, False),
    ((2, 3, 4), 0, True),
    ((2, 3, 4), 1, True),
    ((2, 3, 4), 2, True),
    ((2, 3, 4), -1, True),

    ((2, 3, 4, 5), 0, False),
    ((2, 3, 4, 5), 1, False),
    ((2, 3, 4, 5), 2, False),
    ((2, 3, 4, 5), 3, False),
    ((2, 3, 4, 5), -1, False),
    ((2, 3, 4, 5), -2, False),
    ((2, 3, 4, 5), -3, False),
    ((2, 3, 4, 5), -4, False),
]


@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize(
    "shape, dim, keepdims", MIN_MAX_CASES
)
def test_min_max(operation, shape, dim, keepdims):

    rng = np.random.default_rng(987)

    data = make_data(rng, shape)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    values, indices = getattr(x, operation)(
        dim=dim,
        keepdims=keepdims
    )

    # Values follow the requested keepdims.
    expected_values = getattr(torch, operation)(
        tx,
        dim=dim,
        keepdim=keepdims
    ).values

    # Indices ALWAYS retain the reduced dimension.
    expected_indices = getattr(torch, operation)(
        tx,
        dim=dim,
        keepdim=True
    ).indices

    assert_forward(values, expected_values)

    assert_indices(indices, expected_indices)

    assert values.data.shape == tuple(expected_values.shape)

    actual_indices = (
        indices.data
        if isinstance(indices, Tensor)
        else np.asarray(indices)
    )

    assert actual_indices.shape == tuple(expected_indices.shape)

    # Indices are not part of the differentiable output.
    if isinstance(indices, Tensor):
        assert not indices.requires_grad

    values.sum().backward()
    expected_values.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 7. Global Min and Max
# ============================================================

@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize(
    "shape",
    [
        (5,),
        (2, 3),
        (2, 3, 4),
        (2, 3, 4, 5),
    ]
)
def test_global_min_max(operation, shape):

    rng = np.random.default_rng(1234)

    data = make_data(rng, shape)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    values, indices = getattr(x, operation)(dim=None)

    # Global extremum.
    if operation == "min":
        expected_value = tx.min()
        expected_index = tx.flatten().argmin()
    else:
        expected_value = tx.max()
        expected_index = tx.flatten().argmax()

    assert_forward(values, expected_value)

    # Global flattened index.
    actual_index = (
        indices.data
        if isinstance(indices, Tensor)
        else np.asarray(indices)
    )

    assert actual_index.item() == expected_index.item()

    # Assuming global indices retain all reduced dimensions.
    assert actual_index.shape == (1,) * len(shape)

    values.backward()
    expected_value.backward()

    assert_gradient(x, tx)


# ============================================================
# 8. Tie handling
# ============================================================

@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize(
    "data",
    [
        [[1., 1., 5.], [8., 2., 2.]],
        [[4., 4., 4.], [2., 2., 9.]],
        [[-5., -5., 3.], [7., 1., 1.]],
        [[0., 0., 0.], [0., 0., 0.]],
    ]
)
def test_min_max_ties(operation, data):

    data = np.asarray(data, dtype=np.float64)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    values, indices = getattr(x, operation)(
        dim=1,
        keepdims=False
    )

    expected = getattr(torch, operation)(tx, dim=1)

    assert_forward(values, expected.values)

    # Indices must retain dimensions even when values don't.
    assert_indices(
        indices,
        getattr(torch, operation)(tx, dim=1, keepdim=True).indices
    )

    values.sum().backward()
    expected.values.sum().backward()

    assert_gradient(x, tx)


# ============================================================
# 9. Gradient accumulation / shared computational graph
# ============================================================

def test_gradient_accumulation():

    data = np.array([1., 2., 3., 4.])

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    ours = (x * x + x + x * 2).sum()

    expected = (tx * tx + tx + tx * 2).sum()

    ours.backward()
    expected.backward()

    assert_gradient(x, tx)


def test_multiple_paths_with_broadcasting():

    a = np.array([[1., 2., 3.], [4., 5., 6.]])
    b = np.array([[2., 3., 4.]])

    x = Tensor(a, requires_grad=True)
    y = Tensor(b, requires_grad=True)

    tx = torch.tensor(a, requires_grad=True)
    ty = torch.tensor(b, requires_grad=True)

    ours = ((x * y) + (x + y)).sum()

    expected = ((tx * ty) + (tx + ty)).sum()

    ours.backward()
    expected.backward()

    assert_gradient(x, tx)
    assert_gradient(y, ty)


# ============================================================
# 10. Chained operations
# ============================================================

@pytest.mark.parametrize(
    "shape, dim",
    [
        ((2, 3), 1),
        ((2, 3, 4), 0),
        ((2, 3, 4), 1),
        ((2, 3, 4), 2),
        ((2, 3, 4, 5), -1),
    ]
)
def test_chained_operations(shape, dim):

    rng = np.random.default_rng(5678)

    data = make_data(rng, shape, positive=True)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    # Arithmetic -> mean -> power -> sum.
    ours = ((x * 2.0 + 3.0).mean(dim=dim) ** 2).sum()

    expected = ((tx * 2.0 + 3.0).mean(dim=dim) ** 2).sum()

    assert_forward(ours, expected)

    ours.backward()
    expected.backward()

    assert_gradient(x, tx)


def test_chained_min_max():

    rng = np.random.default_rng(8765)

    data = make_data(rng, (2, 3, 4), positive=True)

    x = Tensor(data, requires_grad=True)
    tx = torch.tensor(data, requires_grad=True)

    min_values, _ = x.min(dim=2)
    max_values, _ = x.max(dim=2)

    expected_min = torch.min(tx, dim=2).values
    expected_max = torch.max(tx, dim=2).values

    ours = (min_values + max_values).sum()
    expected = (expected_min + expected_max).sum()

    assert_forward(ours, expected)

    ours.backward()
    expected.backward()

    assert_gradient(x, tx)
