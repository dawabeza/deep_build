
# tests/ops/test_activation.py

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from deep_build.tensor import Tensor


DTYPE = np.float64
ATOL = 1e-7
RTOL = 1e-6


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------


def assert_forward_close(actual, expected, atol=ATOL, rtol=RTOL):
    np.testing.assert_allclose(
        actual.numpy(),
        expected.detach().cpu().numpy(),
        atol=atol,
        rtol=rtol,
    )


def assert_grad_close(actual, expected, atol=ATOL, rtol=RTOL):
    assert actual.grad is not None
    np.testing.assert_allclose(
        actual.grad.numpy(),
        expected.grad.detach().cpu().numpy(),
        atol=atol,
        rtol=rtol,
    )


def torch_tensor(data, requires_grad=False):
    return torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=requires_grad,
    )


def compare_forward_and_backward(
    operation,
    torch_operation,
    data,
    upstream,
    **kwargs,
):
    """
    Compare:
      - forward output
      - input gradient

    Uses a weighted sum to generate a non-unit upstream gradient.
    """

    x = Tensor(data, requires_grad=True)
    tx = torch_tensor(data, requires_grad=True)

    y = operation(x, **kwargs)
    ty = torch_operation(tx, **kwargs)

    assert_forward_close(y, ty)

    upstream = np.asarray(upstream, dtype=DTYPE)

    loss = (y * Tensor(upstream)).sum()
    tloss = (ty * torch_tensor(upstream)).sum()

    loss.backward()
    tloss.backward()

    assert_grad_close(x, tx)


# ---------------------------------------------------------
# ReLU
# ---------------------------------------------------------

class TestReLU:

    @pytest.mark.parametrize(
        "data",
        [
            [-5.0, -2.0, -0.1, 0.0, 0.1, 2.0, 5.0],
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        x = Tensor(data)
        tx = torch_tensor(data)

        y = x.relu()
        ty = F.relu(tx)

        assert_forward_close(y, ty)

    def test_backward(self):
        data = np.array(
            [-3.0, -1.0, -0.2, 0.2, 1.0, 3.0]
        )

        upstream = np.array(
            [2.0, -3.0, 0.5, 4.0, -2.0, 7.0]
        )

        compare_forward_and_backward(
            lambda x: x.relu(),
            lambda x: F.relu(x),
            data,
            upstream,
        )

    def test_zero_gradient_at_zero(self):
        """
        PyTorch chooses derivative 0 at x == 0.
        Your implementation should follow the same convention.
        """

        data = np.array([-1.0, 0.0, 1.0])
        upstream = np.array([3.0, 5.0, 7.0])

        x = Tensor(data, requires_grad=True)
        tx = torch_tensor(data, requires_grad=True)

        y = x.relu()
        ty = F.relu(tx)

        loss = (y * Tensor(upstream)).sum()
        tloss = (ty * torch_tensor(upstream)).sum()

        loss.backward()
        tloss.backward()

        assert_grad_close(x, tx)

        expected = np.array([0.0, 0.0, 7.0])
        np.testing.assert_allclose(x.grad.numpy(), expected)

    def test_all_negative(self):
        data = -np.abs(np.random.randn(100))
        x = Tensor(data, requires_grad=True)

        y = x.relu()
        y.sum().backward()

        np.testing.assert_array_equal(
            x.grad.numpy(),
            np.zeros_like(data),
        )

    def test_all_positive(self):
        data = np.abs(np.random.randn(100)) + 0.1
        x = Tensor(data, requires_grad=True)

        y = x.relu()
        y.sum().backward()

        np.testing.assert_array_equal(
            x.grad.numpy(),
            np.ones_like(data),
        )


# ---------------------------------------------------------
# Leaky ReLU
# ---------------------------------------------------------

class TestLeakyReLU:

    @pytest.mark.parametrize(
        "negative_slope",
        [0.01, 0.1, 0.2, 0.5, 1.0],
    )
    def test_forward(self, negative_slope):
        data = np.random.randn(8, 16)

        x = Tensor(data)
        tx = torch_tensor(data)

        y = x.lrelu(negative_slope)
        ty = F.leaky_relu(
            tx,
            negative_slope=negative_slope,
        )

        assert_forward_close(y, ty)

    @pytest.mark.parametrize(
        "negative_slope",
        [0.01, 0.1, 0.2, 0.5, 1.0],
    )
    def test_backward(self, negative_slope):
        data = np.array(
            [-5.0, -2.0, -0.1, 0.1, 2.0, 5.0]
        )

        upstream = np.array(
            [2.0, -3.0, 0.5, 4.0, -2.0, 7.0]
        )

        compare_forward_and_backward(
            lambda x, **kw: x.lrelu(negative_slope=kw["negative_slope"]),
            lambda x, **kw: F.leaky_relu(
                x,
                negative_slope=kw["negative_slope"],
            ),
            data,
            upstream,
            negative_slope=negative_slope,
        )

    def test_zero_input(self):
        """
        At zero, PyTorch uses derivative 0 for LeakyReLU.
        """

        data = np.array([-1.0, 0.0, 1.0])
        x = Tensor(data, requires_grad=True)

        y = x.lrelu(0.1)
        y.sum().backward()

        expected = np.array([0.1, 0.1, 1.0])

        np.testing.assert_allclose(
            x.grad.numpy(),
            expected,
        )


# ---------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------

class TestSigmoid:

    @pytest.mark.parametrize(
        "data",
        [
            np.array([-10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0]),
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        x = Tensor(data)
        tx = torch_tensor(data)

        y = x.sigmoid()
        ty = torch.sigmoid(tx)

        assert_forward_close(y, ty)

    def test_backward(self):
        data = np.array(
            [-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0]
        )

        upstream = np.array(
            [2.0, -3.0, 0.5, 4.0, -2.0, 7.0, 1.5, -1.0, 3.0]
        )

        compare_forward_and_backward(
            lambda x: x.sigmoid(),
            lambda x: torch.sigmoid(x),
            data,
            upstream,
        )

    def test_extreme_values(self):
        """
        Sigmoid should remain finite for large positive and negative inputs.
        """

        data = np.array(
            [-1000.0, -500.0, -100.0, 100.0, 500.0, 1000.0]
        )

        x = Tensor(data, requires_grad=True)
        y = x.sigmoid()

        assert np.all(np.isfinite(y.numpy()))

        y.sum().backward()

        assert np.all(np.isfinite(x.grad.numpy()))

    def test_saturation(self):
        """
        Large magnitude inputs should have gradients close to zero.
        """

        data = np.array([-100.0, 100.0])

        x = Tensor(data, requires_grad=True)
        y = x.sigmoid()
        y.sum().backward()

        np.testing.assert_allclose(
            x.grad.numpy(),
            np.zeros_like(data),
            atol=1e-10,
        )


# ---------------------------------------------------------
# Tanh
# ---------------------------------------------------------

class TestTanh:

    @pytest.mark.parametrize(
        "data",
        [
            np.array([-10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0]),
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        x = Tensor(data)
        tx = torch_tensor(data)

        y = x.tanh()
        ty = torch.tanh(tx)

        assert_forward_close(y, ty)

    def test_backward(self):
        data = np.array(
            [-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0]
        )

        upstream = np.array(
            [2.0, -3.0, 0.5, 4.0, -2.0, 7.0, 1.5, -1.0, 3.0]
        )

        compare_forward_and_backward(
            lambda x: x.tanh(),
            lambda x: torch.tanh(x),
            data,
            upstream,
        )

    def test_extreme_values(self):
        data = np.array(
            [-1000.0, -500.0, -100.0, 100.0, 500.0, 1000.0]
        )

        x = Tensor(data, requires_grad=True)
        y = x.tanh()

        assert np.all(np.isfinite(y.numpy()))

        y.sum().backward()

        assert np.all(np.isfinite(x.grad.numpy()))


# ---------------------------------------------------------
# GELU
# ---------------------------------------------------------

class TestGELU:

    @pytest.mark.parametrize(
        "data",
        [
            np.array([-10.0, -5.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0, 10.0]),
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        x = Tensor(data)
        tx = torch_tensor(data)

        y = x.gelu()
        ty = F.gelu(tx, approximate="tanh")

        assert_forward_close(y, ty, atol=1e-7, rtol=1e-6)

    def test_backward(self):
        data = np.array(
            [-10.0, -5.0, -2.0, -1.0, -0.5, 0.0,
             0.5, 1.0, 2.0, 5.0, 10.0]
        )

        upstream = np.array(
            [2.0, -3.0, 0.5, 4.0, -2.0, 7.0,
             1.5, -1.0, 3.0, 0.2, -4.0]
        )

        compare_forward_and_backward(
            lambda x: x.gelu(),
            lambda x: F.gelu(x, approximate="tanh"),
            data,
            upstream,
        )

    def test_near_zero(self):
        data = np.array(
            [-1e-8, -1e-10, 0.0, 1e-10, 1e-8]
        )

        x = Tensor(data, requires_grad=True)
        tx = torch_tensor(data, requires_grad=True)

        y = x.gelu()
        ty = F.gelu(tx, approximate="tanh")

        assert_forward_close(y, ty)

        y.sum().backward()
        ty.sum().backward()

        assert_grad_close(x, tx)

    def test_extreme_values(self):
        data = np.array(
            [-100.0, -50.0, -20.0, 20.0, 50.0, 100.0]
        )

        x = Tensor(data, requires_grad=True)
        y = x.gelu()

        assert np.all(np.isfinite(y.numpy()))

        y.sum().backward()

        assert np.all(np.isfinite(x.grad.numpy()))


# ---------------------------------------------------------
# Graph / gradient accumulation
# ---------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["relu", "lrelu", "sigmoid", "tanh", "gelu"],
)

def test_shared_graph_gradient_accumulation(name):
    data = np.array([-2.0, -0.5, 0.5, 2.0])

    x = Tensor(data, requires_grad=True)
    tx = torch_tensor(data, requires_grad=True)

    if name == "relu":
        op = lambda z: z.relu()
        torch_op = lambda z: F.relu(z)
    elif name == "lrelu":
        op = lambda z: z.lrelu()
        torch_op = lambda z: F.leaky_relu(z, negative_slope=0.01)
    elif name == "sigmoid":
        op = lambda z: z.sigmoid()
        torch_op = lambda z: torch.sigmoid(z)
    elif name == "tanh":
        op = lambda z: z.tanh()
        torch_op = lambda z: torch.tanh(z)
    else:
        op = lambda z: z.gelu()
        torch_op = lambda z: F.gelu(z, approximate="tanh")

    y = op(x) + op(x)
    ty = torch_op(tx) + torch_op(tx)

    y.sum().backward()
    ty.sum().backward()

    assert_grad_close(x, tx)


def activation_torch(x, activation):
    """
    Map the activation lambda to its PyTorch equivalent.
    """
    # The activation lambda is intentionally not introspected.
    # This helper is replaced by explicit operation tests below.
    raise NotImplementedError


# ---------------------------------------------------------
# Composition stress test
# ---------------------------------------------------------

def test_activation_composition():
    """
    Stress a graph containing all five activations.
    """

    rng = np.random.default_rng(42)

    data = rng.normal(size=(4, 8))
    upstream = rng.normal(size=(4, 8))

    x = Tensor(data, requires_grad=True)
    tx = torch_tensor(data, requires_grad=True)

    y = x.relu().lrelu(0.05).sigmoid().tanh().gelu()
    ty = F.gelu(
        torch.tanh(
            torch.sigmoid(
                F.leaky_relu(
                    F.relu(tx),
                    negative_slope=0.05,
                )
            )
        ),
        approximate="tanh",
    )

    assert_forward_close(y, ty)

    loss = (y * Tensor(upstream)).sum()
    tloss = (ty * torch_tensor(upstream)).sum()

    loss.backward()
    tloss.backward()

    assert_grad_close(x, tx)
