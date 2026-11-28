
import numpy as np
import pytest
import torch
import torch.nn as nn

from deep_build.tensor import Tensor
from deep_build.nn.normalization import LayerNorm, BatchNorm1d


DTYPE = np.float64
ATOL = 1e-7
RTOL = 1e-6


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def torch_tensor(data, requires_grad=False):
    return torch.tensor(
        np.asarray(data, dtype=DTYPE),
        dtype=torch.float64,
        requires_grad=requires_grad,
    )


def assert_forward_close(actual, expected):
    np.testing.assert_allclose(
        actual.numpy(),
        expected.detach().numpy(),
        atol=ATOL,
        rtol=RTOL,
    )


def assert_grad_close(custom_tensor, torch_tensor_ref):
    assert custom_tensor.grad is not None
    assert torch_tensor_ref.grad is not None

    np.testing.assert_allclose(
        custom_tensor.grad.numpy(),
        torch_tensor_ref.grad.detach().numpy(),
        atol=ATOL,
        rtol=RTOL,
    )


def copy_affine(custom_module, torch_module):
    """Copy PyTorch affine parameters into the custom module."""

    if getattr(custom_module, "weight", None) is not None:
        custom_module.weight.data[...] = (
            torch_module.weight.detach().numpy()
        )

    if getattr(custom_module, "bias", None) is not None:
        custom_module.bias.data[...] = (
            torch_module.bias.detach().numpy()
        )


def compare_parameter_grad(custom_module, torch_module):
    for name in ("weight", "bias"):
        custom_param = getattr(custom_module, name, None)
        torch_param = getattr(torch_module, name, None)

        if custom_param is None or torch_param is None:
            continue

        assert custom_param.grad is not None
        assert torch_param.grad is not None

        np.testing.assert_allclose(
            custom_param.grad.numpy(),
            torch_param.grad.detach().numpy(),
            atol=ATOL,
            rtol=RTOL,
        )


def compare_forward_backward(
    custom_module,
    torch_module,
    data,
    upstream,
):
    x = Tensor(data, requires_grad=True)
    tx = torch_tensor(data, requires_grad=True)

    y = custom_module(x)
    ty = torch_module(tx)

    assert_forward_close(y, ty)

    # Arbitrary upstream gradient.
    # This tests the real vector-Jacobian product,
    # not merely the special case of summing outputs.
    upstream = np.asarray(upstream, dtype=DTYPE)

    loss = (y * Tensor(upstream)).sum()
    torch_loss = (ty * torch_tensor(upstream)).sum()

    loss.backward()
    torch_loss.backward()

    assert_grad_close(x, tx)
    compare_parameter_grad(custom_module, torch_module)


def get_array(value):
    """Read either a custom Tensor or a NumPy-like buffer."""
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def compare_running_stats(custom_module, torch_module):
    np.testing.assert_allclose(
        get_array(custom_module.running_mean),
        torch_module.running_mean.detach().numpy(),
        atol=ATOL,
        rtol=RTOL,
    )

    np.testing.assert_allclose(
        get_array(custom_module.running_var),
        torch_module.running_var.detach().numpy(),
        atol=ATOL,
        rtol=RTOL,
    )


# ---------------------------------------------------------
# LayerNorm: forward and backward
# ---------------------------------------------------------

class TestLayerNorm:

    @pytest.mark.parametrize(
        "shape, normalized_shape",
        [
            ((4, 8), 8),
            ((16, 32), 32),
            ((4, 10, 16), 16),
            ((2, 3, 4, 8), 8),
            ((3, 4, 5), (4, 5)),
        ],
    )
    def test_forward_backward(self, shape, normalized_shape):
        rng = np.random.default_rng(42)

        data = rng.normal(size=shape)
        upstream = rng.normal(size=shape)

        custom = LayerNorm(normalized_shape).double() if hasattr(
            LayerNorm(normalized_shape), "double"
        ) else LayerNorm(normalized_shape)

        reference = nn.LayerNorm(
            normalized_shape,
            dtype=torch.float64,
        )

        copy_affine(custom, reference)

        compare_forward_backward(
            custom,
            reference,
            data,
            upstream,
        )

        
    def test_different_samples_are_independent(self):
        """
        Changing another sample must not change this sample's
        LayerNorm output.
        """
        rng = np.random.default_rng(11)

        data = rng.normal(size=(4, 8))
        modified = data.copy()
        modified[1] += 1000

        layer = LayerNorm(8)

        y1 = layer(Tensor(data))
        y2 = layer(Tensor(modified))

        np.testing.assert_allclose(
            y1.numpy()[0],
            y2.numpy()[0],
            atol=ATOL,
            rtol=RTOL,
        )

    def test_constant_input(self):
        data = np.full((4, 8), 5.0, dtype=DTYPE)

        custom = LayerNorm(8)
        reference = nn.LayerNorm(8, dtype=torch.float64)

        copy_affine(custom, reference)

        y = custom(Tensor(data))
        ty = reference(torch_tensor(data))

        assert_forward_close(y, ty)

        assert np.all(np.isfinite(y.numpy()))

    def test_non_unit_upstream_gradient(self):
        """
        Explicitly catches implementations that forget
        to multiply by the upstream gradient.
        """
        rng = np.random.default_rng(12)

        data = rng.normal(size=(5, 12))
        upstream = rng.normal(size=(5, 12)) * 3.7

        custom = LayerNorm(12)
        reference = nn.LayerNorm(12, dtype=torch.float64)

        copy_affine(custom, reference)

        compare_forward_backward(
            custom,
            reference,
            data,
            upstream,
        )


# ---------------------------------------------------------
# BatchNorm1d: forward and backward
# ---------------------------------------------------------

class TestBatchNorm1d:

    @pytest.mark.parametrize(
        "shape",
        [
            (8, 4),
            (32, 16),
            (64, 32),
            (8, 16, 10),
            (4, 8, 32),
        ],
    )

    def test_forward_backward(self, shape):
        rng = np.random.default_rng(20)

        data = rng.normal(size=shape)
        upstream = rng.normal(size=shape)

        num_features = shape[1]

        custom = BatchNorm1d(num_features)
        reference = nn.BatchNorm1d(
            num_features,
            dtype=torch.float64,
        )

        copy_affine(custom, reference)

        compare_forward_backward(
            custom,
            reference,
            data,
            upstream,
        )

        # Both modules have processed one training batch.
        compare_running_stats(custom, reference)

    def test_no_affine(self):
        rng = np.random.default_rng(21)

        data = rng.normal(size=(16, 8))
        upstream = rng.normal(size=(16, 8))

        custom = BatchNorm1d(8)
        reference = nn.BatchNorm1d(
            8,
            dtype=torch.float64,
        )

        compare_forward_backward(
            custom,
            reference,
            data,
            upstream,
        )

    def test_running_statistics_update(self):
        rng = np.random.default_rng(22)

        custom = BatchNorm1d(4, momentum=0.1)
        reference = nn.BatchNorm1d(
            4,
            momentum=0.1,
            dtype=torch.float64,
        )

        for _ in range(10):
            data = rng.normal(size=(16, 4)) * 3 + 5

            custom(Tensor(data))
            reference(torch_tensor(data))

            compare_running_stats(custom, reference)

    def test_eval_uses_running_statistics(self):
        rng = np.random.default_rng(23)

        custom = BatchNorm1d(8)
        reference = nn.BatchNorm1d(
            8,
            dtype=torch.float64,
        )

        copy_affine(custom, reference)

        # Train both modules to populate running statistics.
        for _ in range(5):
            data = rng.normal(size=(16, 8)) * 2 + 4

            custom(Tensor(data))
            reference(torch_tensor(data))

        compare_running_stats(custom, reference)

        # Switch to evaluation.
        custom.eval()
        reference.eval()

        data = rng.normal(size=(12, 8)) * 10 - 3

        y = custom(Tensor(data))
        ty = reference(torch_tensor(data))

        assert_forward_close(y, ty)

    def test_eval_does_not_update_running_statistics(self):
        rng = np.random.default_rng(24)

        custom = BatchNorm1d(4)
        reference = nn.BatchNorm1d(4, dtype=torch.float64)

        # Populate statistics.
        for _ in range(5):
            data = rng.normal(size=(16, 4))
            custom(Tensor(data))
            reference(torch_tensor(data))

        mean_before = get_array(custom.running_mean).copy()
        var_before = get_array(custom.running_var).copy()

        custom.eval()
        reference.eval()

        for _ in range(5):
            data = rng.normal(size=(16, 4)) * 100
            custom(Tensor(data))
            reference(torch_tensor(data))

        np.testing.assert_array_equal(
            get_array(custom.running_mean),
            mean_before,
        )
        np.testing.assert_array_equal(
            get_array(custom.running_var),
            var_before,
        )

    def test_batchnorm_depends_on_batch_statistics(self):
        """
        In training mode, changing other samples can change
        the normalized output of the first sample.
        """
        rng = np.random.default_rng(25)

        data = rng.normal(size=(8, 4))
        modified = data.copy()
        modified[1:] += 100

        custom = BatchNorm1d(4)

        y1 = custom(Tensor(data))
        y2 = custom(Tensor(modified))

        assert not np.allclose(
            y1.numpy()[0],
            y2.numpy()[0],
        )

    def test_non_unit_upstream_gradient(self):
        rng = np.random.default_rng(26)

        data = rng.normal(size=(32, 8))
        upstream = rng.normal(size=(32, 8)) * 4.2

        custom = BatchNorm1d(8)
        reference = nn.BatchNorm1d(8, dtype=torch.float64)

        copy_affine(custom, reference)

        compare_forward_backward(
            custom,
            reference,
            data,
            upstream,
        )

    def test_small_batch(self):
        """
        BatchNorm training needs more than one value per channel.
        """
        custom = BatchNorm1d(8)
        reference = nn.BatchNorm1d(8, dtype=torch.float64)

        data = np.random.default_rng(27).normal(size=(2, 8))

        y = custom(Tensor(data))
        ty = reference(torch_tensor(data))

        assert_forward_close(y, ty)


# ---------------------------------------------------------
# Edge cases and integration
# ---------------------------------------------------------

class TestNormalizationIntegration:

    def test_layernorm_after_linear(self):
        rng = np.random.default_rng(30)

        x = Tensor(
            rng.normal(size=(8, 16)),
            requires_grad=True,
        )

        from deep_build.nn.linear import Linear

        linear = Linear(16, 32)
        norm = LayerNorm(32)

        y = norm(linear(x))

        assert y.shape() == (8, 32)

        loss = (y * y).mean()
        loss.backward()

        assert x.grad is not None

    def test_batchnorm_after_linear(self):
        rng = np.random.default_rng(31)

        x = Tensor(
            rng.normal(size=(16, 8)),
            requires_grad=True,
        )

        from deep_build.nn.linear import Linear

        linear = Linear(8, 32)
        norm = BatchNorm1d(32)

        y = norm(linear(x))

        assert y.shape() == (16, 32)

        loss = (y * y).mean()
        loss.backward()

        assert x.grad is not None

    def test_repeated_forward_backward(self):
        """
        Ensure gradients and running statistics remain valid
        across multiple training iterations.
        """
        rng = np.random.default_rng(32)

        layer = BatchNorm1d(16)

        for _ in range(20):
            data = rng.normal(size=(32, 16))

            x = Tensor(data, requires_grad=True)
            y = layer(x)

            loss = (y * y).mean()
            loss.backward()

            assert x.grad is not None
            assert np.all(np.isfinite(x.grad.numpy()))

            assert np.all(np.isfinite(
                get_array(layer.running_mean)
            ))
            assert np.all(np.isfinite(
                get_array(layer.running_var)
            ))
