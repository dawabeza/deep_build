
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


def check_getitem(data, index, weights=None):
    """
    Compare custom Tensor indexing against PyTorch,
    including backward gradients.
    """

    x = Tensor(data, requires_grad=True)
    out = x[index]

    tx = torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=True,
    )
    tout = tx[index]

    # Forward
    assert_close(out.data, tout.detach().numpy())
    print("forward works")

    # Scalar-only backward
    if out.data.ndim == 0:
        out.backward()
        tout.backward()
    else:
        if weights is None:
            weights = np.random.randn(*out.data.shape)

        w = Tensor(weights)
        tw = torch.tensor(weights, dtype=torch.float64)

        (out * w).sum().backward()
        (tout * tw).sum().backward()

    # Backward
    assert_close(x.grad.data, tx.grad.numpy())


def check_gather(data, indices, dim, weights=None):
    """
    Compare custom gather against torch.gather,
    including backward gradients.
    """

    x = Tensor(data, requires_grad=True)
    index = Tensor(indices)

    out = x.gather(index, dim)

    tx = torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=True,
    )

    tindex = torch.tensor(indices, dtype=torch.long)
    tout = torch.gather(tx, dim, tindex)

    # Forward
    assert_close(out.data, tout.detach().numpy())

    # Scalar-only backward
    if out.data.ndim == 0:
        out.backward()
        tout.backward()
    else:
        if weights is None:
            weights = np.random.randn(*out.data.shape)

        w = Tensor(weights)
        tw = torch.tensor(weights, dtype=torch.float64)

        (out * w).sum().backward()
        (tout * tw).sum().backward()

    # Backward
    assert_close(x.grad.data, tx.grad.numpy())


# ============================================================
# GETITEM: Basic indexing
# ============================================================

@pytest.mark.parametrize("index", [
    0,
    1,
    -1,
    slice(None),
    slice(1, 3),
    slice(None, None, 2),
    (0, 1),
    (1, slice(None)),
    (slice(None), 2),
    (1, 2),
])
def test_getitem_basic_2d(index):
    data = np.arange(12, dtype=np.float64).reshape(3, 4)
    check_getitem(data, index)


def test_getitem_1d():
    data = np.array([10., 20., 30., 40., 50.])

    for index in [0, -1, slice(1, 4), slice(None, None, 2)]:
        check_getitem(data, index)


def test_getitem_3d():
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)

    indices = [
        0,
        -1,
        (0, 1),
        (1, 2, 3),
        (slice(None), 1, slice(None)),
        (slice(None), slice(None), 2),
        (1, slice(None), slice(1, 3)),
    ]

    for index in indices:
        check_getitem(data, index)


# ============================================================
# GETITEM: Advanced indexing
# ============================================================

def test_getitem_integer_array_indexing():
    data = np.arange(20, dtype=np.float64).reshape(5, 4)

    check_getitem(data, [0, 2, 4])
    check_getitem(data, np.array([4, 1, 1, 0]))


def test_getitem_tuple_of_integer_arrays():
    data = np.arange(25, dtype=np.float64).reshape(5, 5)

    index = (
        np.array([0, 2, 4]),
        np.array([1, 3, 0]),
    )

    check_getitem(data, index)


def test_getitem_repeated_indices_accumulate_gradients():
    data = np.array([10., 20., 30., 40.])
    index = np.array([1, 1, 1, 3, 3])

    check_getitem(data, index)


def test_getitem_boolean_mask():
    data = np.arange(12, dtype=np.float64).reshape(3, 4)

    mask = np.array([
        [True, False, True, False],
        [False, True, False, True],
        [True, True, False, False],
    ])

    check_getitem(data, mask)


def test_getitem_ellipsis():
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)

    check_getitem(data, (..., 1))
    check_getitem(data, (1, ..., 2))


def test_getitem_newaxis():
    data = np.arange(12, dtype=np.float64).reshape(3, 4)

    check_getitem(data, None)
    check_getitem(data, (None, slice(None), slice(None)))
    check_getitem(data, (slice(None), None, slice(None)))


# ============================================================
# GETITEM: Gradient routing
# ============================================================

def test_getitem_nonuniform_gradient():
    data = np.arange(12, dtype=np.float64).reshape(3, 4)
    index = (slice(None), [1, 3])

    weights = np.array([
        [1., 2.],
        [3., 4.],
        [5., 6.],
    ])

    check_getitem(data, index, weights)


def test_getitem_gradient_accumulation():
    data = np.array([1., 2., 3., 4.])

    x = Tensor(data, requires_grad=True)

    a = x[[0, 1, 1]]
    b = x[[1, 2, 2, 2]]

    loss = (a * 2).sum() + (b * 3).sum()
    loss.backward()

    expected = np.array([2., 8., 9., 0.])

    assert_close(x.grad.data, expected)


def test_getitem_shared_subgraph():
    data = np.arange(6, dtype=np.float64)

    x = Tensor(data, requires_grad=True)

    a = x[[0, 1, 2]]
    b = x[[1, 2, 3]]

    loss = (a * 2).sum() + (b * 3).sum()
    loss.backward()

    expected = np.array([2., 5., 5., 3., 0., 0.])

    assert_close(x.grad.data, expected)


# ============================================================
# SETITEM: Mutation contract
# ============================================================

def test_setitem_scalar_assignment():
    x = Tensor([1., 2., 3.])

    x[1] = 100.

    assert_close(x.data, [1., 100., 3.])


def test_setitem_slice_assignment():
    x = Tensor([1., 2., 3., 4.])

    x[1:3] = [10., 20.]

    assert_close(x.data, [1., 10., 20., 4.])


def test_setitem_array_assignment():
    x = Tensor(np.zeros((3, 3)))

    x[[0, 2]] = [[1., 2., 3.], [4., 5., 6.]]

    expected = np.array([
        [1., 2., 3.],
        [0., 0., 0.],
        [4., 5., 6.],
    ])

    assert_close(x.data, expected)


def test_setitem_rejects_requires_grad_tensor():
    x = Tensor([1., 2., 3.], requires_grad=True)

    with pytest.raises(RuntimeError):
        x[0] = 100.

    assert_close(x.data, [1., 2., 3.])


def test_setitem_rejects_requires_grad_tensor_for_slice():
    x = Tensor([1., 2., 3., 4.], requires_grad=True)

    with pytest.raises(RuntimeError):
        x[1:3] = [10., 20.]

    assert_close(x.data, [1., 2., 3., 4.])


# ============================================================
# GATHER: Basic cases
# ============================================================

def test_gather_2d_axis_0():
    data = np.arange(20, dtype=np.float64).reshape(5, 4)

    indices = np.array([
        [0, 1],
        [2, 3],
        [4, 0],
    ])

    check_gather(data, indices, dim=0)


def test_gather_2d_axis_1():
    data = np.arange(20, dtype=np.float64).reshape(4, 5)

    indices = np.array([
        [0, 1, 2],
        [4, 3, 2],
        [1, 1, 0],
        [3, 2, 1],
    ])

    check_gather(data, indices, dim=1)


def test_gather_3d():
    data = np.arange(60, dtype=np.float64).reshape(3, 4, 5)

    indices = np.array([
        [[0, 1], [2, 3]],
        [[1, 2], [3, 0]],
        [[4, 3], [2, 1]],
    ])

    check_gather(data, indices, dim=2)


def test_gather_negative_dimension():
    data = np.arange(24, dtype=np.float64).reshape(2, 3, 4)

    indices = np.array([
        [[0, 2], [1, 3], [2, 0]],
        [[3, 1], [0, 2], [1, 3]],
    ])

    check_gather(data, indices, dim=-1)


# ============================================================
# GATHER: Gradient behavior
# ============================================================

def test_gather_repeated_indices():
    data = np.array([
        [10., 20., 30., 40.],
        [50., 60., 70., 80.],
    ])

    indices = np.array([
        [1, 1, 1],
        [2, 2, 0],
    ])

    check_gather(data, indices, dim=1)


def test_gather_nonuniform_upstream_gradient():
    data = np.arange(12, dtype=np.float64).reshape(3, 4)

    indices = np.array([
        [0, 1],
        [2, 2],
        [3, 0],
    ])

    weights = np.array([
        [1., 2.],
        [3., 4.],
        [5., 6.],
    ])

    check_gather(data, indices, dim=1, weights=weights)


def test_gather_repeated_indices_accumulate():
    data = np.arange(12, dtype=np.float64).reshape(3, 4)

    indices = np.array([
        [1, 1, 1],
        [2, 2, 0],
        [3, 3, 3],
    ])

    check_gather(data, indices, dim=1)


def test_gather_smaller_index_shape():
    data = np.arange(60, dtype=np.float64).reshape(3, 4, 5)

    indices = np.array([
        [[0, 1], [2, 3]],
        [[1, 2], [3, 0]],
    ])

    check_gather(data, indices, dim=2)


def test_gather_single_element():
    data = np.array([
        [10., 20., 30.],
        [40., 50., 60.],
    ])

    indices = np.array([
        [2],
        [0],
    ])

    check_gather(data, indices, dim=1)


# ============================================================
# Composition tests
# ============================================================

def test_indexing_then_arithmetic():
    data = np.arange(20, dtype=np.float64).reshape(5, 4)

    x = Tensor(data, requires_grad=True)

    a = x[[0, 2, 4]]
    b = x[[1, 3]]

    loss = (a * 2).sum() + (b * 3).sum()
    loss.backward()

    expected = np.zeros_like(data)
    expected[[0, 2, 4]] += 2
    expected[[1, 3]] += 3

    assert_close(x.grad.data, expected)


def test_gather_then_arithmetic():
    data = np.arange(20, dtype=np.float64).reshape(4, 5)

    indices = np.array([
        [0, 2],
        [1, 3],
        [4, 0],
        [2, 2],
    ])

    x = Tensor(data, requires_grad=True)
    out = x.gather(Tensor(indices), dim=1)

    loss = (out * 3).sum()
    loss.backward()

    expected = np.zeros_like(data)

    for i in range(data.shape[0]):
        np.add.at(expected[i], indices[i], 3.)

    assert_close(x.grad.data, expected)


def test_deep_indexing_graph():
    data = np.arange(100, dtype=np.float64)

    x = Tensor(data, requires_grad=True)
    out = x

    for _ in range(100):
        out = out[[0, 1, 2, 3, 4]]

    loss = out.sum()
    loss.backward()

    expected = np.zeros_like(data)
    expected[:5] = 1.

    assert_close(x.grad.data, expected)


# ============================================================
# Randomized stress tests
# ============================================================

def test_randomized_getitem():
    rng = np.random.default_rng(42)

    for _ in range(50):
        data = rng.normal(size=(5, 6))

        rows = rng.integers(0, 5, size=4)
        cols = rng.integers(0, 6, size=4)

        index = (rows, cols)

        check_getitem(data, index)


def test_randomized_gather():
    rng = np.random.default_rng(42)

    for _ in range(50):
        data = rng.normal(size=(4, 6))

        indices = rng.integers(
            0,
            6,
            size=(4, 5),
        )

        check_gather(data, indices, dim=1)


def test_large_tensor_indexing():
    rng = np.random.default_rng(42)

    data = rng.normal(size=(128, 128))
    indices = rng.integers(0, 128, size=256)

    check_getitem(data, indices)


def test_large_tensor_gather():
    rng = np.random.default_rng(42)

    data = rng.normal(size=(128, 128))

    indices = rng.integers(
        0,
        128,
        size=(128, 64),
    )

    check_gather(data, indices, dim=1)
