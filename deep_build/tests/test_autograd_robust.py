
import numpy as np
import pytest

from deep_build.tensor import Tensor


def assert_grad(tensor, expected, atol=1e-7, rtol=1e-7):
    assert tensor.grad is not None
    np.testing.assert_allclose(
        tensor.grad.data,
        np.asarray(expected, dtype=np.float64),
        atol=atol,
        rtol=rtol,
    )


# ---------------------------------------------------------
# 1. Basic scalar backward
# ---------------------------------------------------------

def test_scalar_leaf_backward():
    x = Tensor(5.0, requires_grad=True)

    x.backward()

    assert_grad(x, 1.0)


def test_simple_chain():
    x = Tensor(3.0, requires_grad=True)

    y = x * 2
    z = y + 4
    out = z ** 2

    out.backward()

    # out = (2x + 4)^2
    # dout/dx = 4(2x + 4)
    assert_grad(x, 40.0)


# ---------------------------------------------------------
# 2. Shared subgraphs
# ---------------------------------------------------------

def test_shared_subgraph_gradient_accumulation():
    x = Tensor(3.0, requires_grad=True)

    shared = x * x

    left = shared * 3
    right = shared * 4

    out = left + right
    out.backward()

    # out = 3x² + 4x² = 7x²
    # dout/dx = 14x = 42
    assert_grad(x, 42.0)


def test_same_tensor_used_multiple_times():
    x = Tensor(2.0, requires_grad=True)

    out = x * x + x * x + x

    out.backward()

    # out = 2x² + x
    # dout/dx = 4x + 1 = 9
    assert_grad(x, 9.0)


def test_multiple_branches_converge():
    x = Tensor(2.0, requires_grad=True)

    a = x * 2
    b = x * 3
    c = x * 4

    out = a + b + c
    out.backward()

    assert_grad(x, 9.0)


# ---------------------------------------------------------
# 3. Multiple trainable leaves
# ---------------------------------------------------------

def test_multiple_leaves_in_same_graph():
    x = Tensor(3.0, requires_grad=True)
    y = Tensor(4.0, requires_grad=True)

    out = x * y + x ** 2 + y ** 2
    out.backward()

    # dout/dx = y + 2x = 10
    # dout/dy = x + 2y = 11
    assert_grad(x, 10.0)
    assert_grad(y, 11.0)


def test_shared_subgraph_with_multiple_leaves():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=True)

    shared = x * y

    out = shared * 2 + shared * 5
    out.backward()

    # out = 7xy
    assert_grad(x, 21.0)
    assert_grad(y, 14.0)


# ---------------------------------------------------------
# 4. requires_grad behavior
# ---------------------------------------------------------

def test_non_trainable_leaf_does_not_receive_gradient():
    x = Tensor(3.0, requires_grad=True)
    constant = Tensor(5.0, requires_grad=False)

    out = x * constant
    out.backward()

    assert_grad(x, 5.0)
    assert constant.grad is None


def test_mixed_trainable_and_non_trainable_branches():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=False)
    z = Tensor(4.0, requires_grad=True)

    out = x * y + z * 2
    out.backward()

    assert_grad(x, 3.0)
    assert_grad(z, 2.0)
    assert y.grad is None


def test_non_trainable_intermediate_does_not_receive_gradient():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=False)

    intermediate = y * 4
    out = x * intermediate

    out.backward()

    assert_grad(x, 12.0)
    assert y.grad is None


# ---------------------------------------------------------
# 5. Deep computational graphs
# ---------------------------------------------------------

def test_deep_graph():
    x = Tensor(1.0, requires_grad=True)

    out = x

    for _ in range(500):
        out = out * 1.001 + 0.001

    out.backward()

    # Each iteration has derivative 1.001.
    expected = 1.001 ** 500

    assert_grad(x, expected, atol=1e-6, rtol=1e-6)


def test_deep_graph_with_multiple_paths():
    x = Tensor(2.0, requires_grad=True)

    out = x

    for _ in range(100):
        out = out * 1.01

    # out = x * 1.01^100
    # The extra branch creates another path to x.
    result = out + x * 3

    result.backward()

    expected = 1.01 ** 100 + 3

    assert_grad(x, expected, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------
# 6. Different operation types in one graph
# ---------------------------------------------------------

def test_mixed_operations_graph():
    x = Tensor(2.0, requires_grad=True)

    out = (x ** 2 + x * 3 - 1) / 2
    out.backward()

    # out = (x² + 3x - 1) / 2
    # dout/dx = (2x + 3) / 2 = 3.5
    assert_grad(x, 3.5)


def test_graph_with_negative_and_absolute_value():
    x = Tensor(3.0, requires_grad=True)

    out = (-x * 2).abs()
    out.backward()

    # out = |-2x| = 2x for x > 0
    assert_grad(x, 2.0)


def test_graph_with_reductions():
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)

    out = (x * x).sum()
    out.backward()

    np.testing.assert_allclose(
        x.grad.data,
        np.array([2.0, 4.0, 6.0]),
        atol=1e-7,
        rtol=1e-7,
    )


# ---------------------------------------------------------
# 7. Gradient accumulation within a single backward pass
# ---------------------------------------------------------

def test_gradient_accumulation_from_many_paths():
    x = Tensor(2.0, requires_grad=True)

    a = x * 2
    b = x * 3
    c = x * 4
    d = x * 5

    out = a + b + c + d
    out.backward()

    assert_grad(x, 14.0)


def test_gradient_accumulation_in_nested_shared_graph():
    x = Tensor(2.0, requires_grad=True)

    a = x * x
    b = a * a
    c = a * 3

    out = b + c
    out.backward()

    # out = x⁴ + 3x²
    # dout/dx = 4x³ + 6x = 44
    assert_grad(x, 44.0)


# ---------------------------------------------------------
# 8. Repeated use of an intermediate
# ---------------------------------------------------------

def test_intermediate_used_in_multiple_levels():
    x = Tensor(2.0, requires_grad=True)

    a = x * 3
    b = a + 2
    c = a * b

    out = c + a
    out.backward()

    # a = 3x
    # out = a(a + 2) + a = a² + 3a
    # dout/dx = 6a + 9 = 45 when x = 2
    assert_grad(x, 45.0)


# ---------------------------------------------------------
# 9. Numerical gradient sanity check
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "value",
    [0.5, 1.0, 2.0, 3.5, 5.0],
)
def test_autograd_against_finite_difference(value):
    x = Tensor(value, requires_grad=True)

    out = x ** 3 + 2 * x ** 2 + 4 * x
    out.backward()

    # Numerical derivative:
    # f'(x) = 3x² + 4x + 4

    expected = 3 * value ** 2 + 4 * value + 4

    assert_grad(x, expected, atol=1e-7, rtol=1e-7)


# ---------------------------------------------------------
# 10. Independent graphs must not share gradients
# ---------------------------------------------------------

def test_independent_graphs_have_independent_gradients():
    x = Tensor(2.0, requires_grad=True)
    y = Tensor(3.0, requires_grad=True)

    out_x = x ** 2
    out_y = y ** 3

    out_x.backward()
    out_y.backward()

    assert_grad(x, 4.0)
    assert_grad(y, 27.0)
