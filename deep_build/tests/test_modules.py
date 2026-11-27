
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from deep_build.tensor import Tensor
from deep_build.nn.activations import ReLU, LeakyReLU, GELU, Tanh
from deep_build.nn.regularization import Dropout


DTYPE = np.float64
ATOL = 1e-7
RTOL = 1e-6


# =========================================================
# Helpers
# =========================================================

def torch_tensor(data, requires_grad=False):
    return torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=requires_grad,
    )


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


def compare_module_forward_backward(
    module,
    torch_operation,
    data,
    upstream,
):
    x = Tensor(data, requires_grad=True)
    tx = torch_tensor(data, requires_grad=True)

    y = module(x)
    ty = torch_operation(tx)

    # Forward comparison
    assert_forward_close(y, ty)

    # Non-unit upstream gradient
    upstream = np.asarray(upstream, dtype=DTYPE)

    loss = (y * Tensor(upstream)).sum()
    tloss = (ty * torch_tensor(upstream)).sum()

    loss.backward()
    tloss.backward()

    # Backward comparison
    assert_grad_close(x, tx)


# =========================================================
# ReLU
# =========================================================

class TestReLU:

    @pytest.mark.parametrize(
        "data",
        [
            np.array([-5., -2., -0.1, 0., 0.1, 2., 5.]),
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        module = ReLU()

        x = Tensor(data)
        tx = torch_tensor(data)

        assert_forward_close(module(x), F.relu(tx))

    def test_backward(self):
        data = np.array([-3., -1., -0.2, 0.2, 1., 3.])
        upstream = np.array([2., -3., 0.5, 4., -2., 7.])

        compare_module_forward_backward(
            ReLU(),
            F.relu,
            data,
            upstream,
        )

    def test_gradient_at_zero(self):
        data = np.array([-1., 0., 1.])
        x = Tensor(data, requires_grad=True)

        y = ReLU()(x)
        y.sum().backward()

        np.testing.assert_allclose(
            x.grad.numpy(),
            [0., 0., 1.],
        )

    def test_all_negative(self):
        data = -np.abs(np.random.randn(100))
        x = Tensor(data, requires_grad=True)

        ReLU()(x).sum().backward()

        np.testing.assert_array_equal(
            x.grad.numpy(),
            np.zeros_like(data),
        )


# =========================================================
# LeakyReLU
# =========================================================

class TestLeakyReLU:

    @pytest.mark.parametrize(
        "negative_slope",
        [0.01, 0.1, 0.2, 0.5, 1.0],
    )
    def test_forward(self, negative_slope):
        data = np.random.randn(8, 16)

        module = LeakyReLU(negative_slope)

        x = Tensor(data)
        tx = torch_tensor(data)

        ty = F.leaky_relu(
            tx,
            negative_slope=negative_slope,
        )

        assert_forward_close(module(x), ty)

    @pytest.mark.parametrize(
        "negative_slope",
        [0.01, 0.1, 0.2, 0.5],
    )
    def test_backward(self, negative_slope):
        data = np.array([-5., -2., -0.1, 0.1, 2., 5.])
        upstream = np.array([2., -3., 0.5, 4., -2., 7.])

        compare_module_forward_backward(
            LeakyReLU(negative_slope),
            lambda x: F.leaky_relu(
                x,
                negative_slope=negative_slope,
            ),
            data,
            upstream,
        )

    def test_gradient_at_zero(self):
        x = Tensor([-1., 0., 1.], requires_grad=True)

        LeakyReLU(0.1)(x).sum().backward()

        np.testing.assert_allclose(
            x.grad.numpy(),
            [0.1, 0.1, 1.],
        )


# =========================================================
# GELU
# =========================================================

class TestGELU:

    @pytest.mark.parametrize(
        "data",
        [
            np.array([-10., -5., -2., -1., 0., 1., 2., 5., 10.]),
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        module = GELU()

        x = Tensor(data)
        tx = torch_tensor(data)

        ty = F.gelu(tx, approximate="tanh")

        assert_forward_close(module(x), ty)

    def test_backward(self):
        data = np.array(
            [-10., -5., -2., -1., -0.5, 0.,
             0.5, 1., 2., 5., 10.]
        )

        upstream = np.array(
            [2., -3., 0.5, 4., -2., 7.,
             1.5, -1., 3., 0.2, -4.]
        )

        compare_module_forward_backward(
            GELU(),
            lambda x: F.gelu(x, approximate="tanh"),
            data,
            upstream,
        )

    def test_near_zero(self):
        data = np.array([-1e-8, -1e-10, 0., 1e-10, 1e-8])

        compare_module_forward_backward(
            GELU(),
            lambda x: F.gelu(x, approximate="tanh"),
            data,
            np.ones_like(data),
        )


# =========================================================
# Tanh
# =========================================================

class TestTanh:

    @pytest.mark.parametrize(
        "data",
        [
            np.array([-10., -5., -1., 0., 1., 5., 10.]),
            np.random.randn(100),
            np.random.randn(8, 16),
            np.random.randn(4, 3, 8, 8),
        ],
    )
    def test_forward(self, data):
        module = Tanh()

        x = Tensor(data)
        tx = torch_tensor(data)

        assert_forward_close(module(x), torch.tanh(tx))

    def test_backward(self):
        data = np.array([-10., -5., -2., -1., 0., 1., 2., 5., 10.])
        upstream = np.array([2., -3., 0.5, 4., -2., 7., 1.5, -1., 3.])

        compare_module_forward_backward(
            Tanh(),
            torch.tanh,
            data,
            upstream,
        )


# =========================================================
# Dropout
# =========================================================

class TestDropout:

    def test_eval_returns_input_unchanged(self):
        data = np.random.randn(8, 16)

        x = Tensor(data)
        module = Dropout(p=0.5)
        module.eval()

        y = module(x)

        np.testing.assert_array_equal(
            y.numpy(),
            data,
        )

    def test_eval_preserves_identity(self):
        """
        In evaluation mode, dropout should ideally return x itself,
        not create an unnecessary operation.
        """
        x = Tensor(np.random.randn(4, 4))

        module = Dropout(p=0.5)
        module.eval()

        assert module(x) is x

    def test_p_zero(self):
        data = np.random.randn(8, 16)

        x = Tensor(data)
        module = Dropout(p=0.0)

        y = module(x)

        np.testing.assert_array_equal(
            y.numpy(),
            data,
        )

    def test_p_one_rejected(self):
        """
        Standard inverted dropout requires 0 <= p < 1.
        """
        with pytest.raises((ValueError, AssertionError)):
            Dropout(p=1.0)

    def test_invalid_probability(self):
        for p in [-0.1, 1.1, 2.0]:
            with pytest.raises((ValueError, AssertionError)):
                Dropout(p=p)

    def test_training_changes_values(self):
        """
        With p=0.5 and a large input, dropout should zero
        a substantial portion of the elements.
        """
        np.random.seed(42)

        data = np.ones((1000, 1000))
        x = Tensor(data)

        module = Dropout(p=0.5)
        module.train()

        y = module(x).numpy()

        zero_ratio = np.mean(y == 0)

        assert 0.45 < zero_ratio < 0.55

    def test_training_scaling(self):
        """
        Inverted dropout should scale retained values by 1/(1-p).
        """
        np.random.seed(42)

        data = np.ones((1000, 1000))
        x = Tensor(data)

        p = 0.5
        module = Dropout(p=p)
        module.train()

        y = module(x).numpy()

        unique_values = np.unique(y)

        np.testing.assert_allclose(
            unique_values,
            [0., 1. / (1. - p)],
        )

    def test_training_backward(self):
        """
        Gradients should be zero where the mask is zero,
        and scaled by 1/(1-p) where the mask is one.
        """
        np.random.seed(123)

        data = np.ones((100, 100))
        upstream = np.random.randn(100, 100)

        x = Tensor(data, requires_grad=True)

        module = Dropout(p=0.5)
        module.train()

        y = module(x)
        loss = (y * Tensor(upstream)).sum()
        loss.backward()

        grad = x.grad.numpy()

        # Every gradient must be either zero or twice upstream.
        retained = np.isclose(grad, 2.0 * upstream)
        dropped = np.isclose(grad, 0.0)

        assert np.all(retained | dropped)

        # Both retained and dropped values should exist.
        assert np.any(retained)
        assert np.any(dropped)

    def test_eval_backward(self):
        """
        In evaluation mode, dropout is identity.
        Therefore gradients should pass through unchanged.
        """
        data = np.random.randn(8, 16)
        upstream = np.random.randn(8, 16)

        x = Tensor(data, requires_grad=True)

        module = Dropout(p=0.5)
        module.eval()

        y = module(x)
        loss = (y * Tensor(upstream)).sum()
        loss.backward()

        np.testing.assert_allclose(
            x.grad.numpy(),
            upstream,
        )

    def test_train_eval_transition(self):
        data = np.ones((100, 100))
        x = Tensor(data)

        module = Dropout(p=0.5)

        module.train()
        train_output = module(x).numpy()

        module.eval()
        eval_output = module(x).numpy()

        assert np.any(train_output == 0)

        np.testing.assert_array_equal(
            eval_output,
            data,
        )

    def test_p_zero_backward(self):
        data = np.random.randn(8, 16)
        upstream = np.random.randn(8, 16)

        x = Tensor(data, requires_grad=True)

        module = Dropout(p=0.0)
        y = module(x)

        loss = (y * Tensor(upstream)).sum()
        loss.backward()

        np.testing.assert_allclose(
            x.grad.numpy(),
            upstream,
        )


# =========================================================
# Module integration
# =========================================================

class TestModuleIntegration:

    def test_activation_module_is_callable(self):
        x = Tensor([-2., -1., 0., 1., 2.])

        modules = [
            ReLU(),
            LeakyReLU(),
            GELU(),
            Tanh(),
        ]

        for module in modules:
            y = module(x)

            assert isinstance(y, Tensor)

    def test_dropout_training_state(self):
        module = Dropout(p=0.5)

        module.eval()
        assert module.training is False

        module.train()
        assert module.training is True

    def test_activation_composition(self):
        data = np.random.randn(8, 16)

        x = Tensor(data, requires_grad=True)

        model = ReLU()
        y = model(x)

        y = LeakyReLU(0.1)(y)
        y = GELU()(y)
        y = Tanh()(y)

        y.sum().backward()

        assert x.grad is not None
        assert np.all(np.isfinite(x.grad.numpy()))
