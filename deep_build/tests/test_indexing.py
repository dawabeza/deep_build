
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

    expected = np.array([2., 7., 9., 0.])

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




def test_large_tensor_indexing():
    rng = np.random.default_rng(42)

    data = rng.normal(size=(128, 128))
    indices = rng.integers(0, 128, size=256)

    check_getitem(data, indices)


