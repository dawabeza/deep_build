
import numpy as np
import pytest
import torch
import torch.nn as nn

from deep_build.tensor import Tensor
from deep_build.nn.parameter import Parameter
from deep_build.nn.modules.linear import Linear


DTYPE = torch.float64


def to_numpy(tensor):
    return tensor.detach().cpu().numpy()


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def create_matching_layers(in_features, out_features, bias=True):
    ours = Linear(in_features, out_features, bias=bias)

    reference = nn.Linear(
        in_features,
        out_features,
        bias=bias,
        dtype=DTYPE
    )

    weight = np.random.randn(out_features, in_features)
    ours.weight.data = weight.copy()

    with torch.no_grad():
        reference.weight.copy_(torch.tensor(weight, dtype=DTYPE))

    if bias:
        bias_data = np.random.randn(out_features)
        ours.bias.data = bias_data.copy()

        with torch.no_grad():
            reference.bias.copy_(
                torch.tensor(bias_data, dtype=DTYPE)
            )

    return ours, reference


# --------------------------------------------------
# 1. Initialization
# --------------------------------------------------

def test_linear_initialization():
    layer = Linear(3, 5)

    assert layer.in_features == 3
    assert layer.out_features == 5

    assert isinstance(layer.weight, Parameter)
    assert isinstance(layer.bias, Parameter)

    assert layer.weight.shape() == (5, 3)
    assert layer.bias.shape() == (5,)

    assert layer.weight.requires_grad
    assert layer.bias.requires_grad


def test_linear_without_bias():
    layer = Linear(3, 5, bias=False)

    assert isinstance(layer.weight, Parameter)
    assert layer.bias is None

    assert layer.weight.shape() == (5, 3)


# --------------------------------------------------
# 2. Parameter registration
# --------------------------------------------------

def test_linear_parameter_registration():
    layer = Linear(3, 5)

    params = list(layer.parameters())

    assert len(params) == 2
    assert any(p is layer.weight for p in params)
    assert any(p is layer.bias for p in params)


def test_linear_parameter_registration_without_bias():
    layer = Linear(3, 5, bias=False)

    params = list(layer.parameters())

    assert len(params) == 1
    assert params[0] is layer.weight


# --------------------------------------------------
# 3. Forward comparison
# --------------------------------------------------

@pytest.mark.parametrize(
    "batch_size,in_features,out_features,bias",
    [
        (1, 3, 2, True),
        (2, 3, 5, True),
        (8, 10, 4, True),
        (16, 20, 12, True),
        (32, 5, 7, False),
        (4, 128, 64, True),
    ]
)
def test_linear_forward_against_torch(
    batch_size,
    in_features,
    out_features,
    bias
):
    ours, reference = create_matching_layers(
        in_features,
        out_features,
        bias
    )

    x_data = np.random.randn(batch_size, in_features)

    x_ours = Tensor(x_data)
    x_torch = torch.tensor(
        x_data,
        dtype=DTYPE,
        requires_grad=True
    )

    output_ours = ours(x_ours)
    output_torch = reference(x_torch)

    assert output_ours.shape() == tuple(output_torch.shape)

    np.testing.assert_allclose(
        output_ours.data,
        to_numpy(output_torch),
        rtol=1e-7,
        atol=1e-9
    )


# --------------------------------------------------
# 4. Gradient comparison
# --------------------------------------------------

@pytest.mark.parametrize(
    "batch_size,in_features,out_features,bias",
    [
        (1, 3, 2, True),
        (4, 3, 5, True),
        (8, 10, 4, True),
        (16, 20, 12, True),
        (5, 7, 3, False),
    ]
)
def test_linear_gradients_against_torch(
    batch_size,
    in_features,
    out_features,
    bias
):
    ours, reference = create_matching_layers(
        in_features,
        out_features,
        bias
    )

    x_data = np.random.randn(batch_size, in_features)

    x_ours = Tensor(x_data, requires_grad=True)
    x_torch = torch.tensor(
        x_data,
        dtype=DTYPE,
        requires_grad=True
    )

    output_ours = ours(x_ours)
    output_torch = reference(x_torch)

    # Use identical arbitrary upstream gradients.
    upstream = np.random.randn(batch_size, out_features)

    loss_ours = (output_ours * Tensor(upstream)).sum()
    loss_torch = (
        output_torch
        * torch.tensor(upstream, dtype=DTYPE)
    ).sum()

    loss_ours.backward()
    loss_torch.backward()

    # Input gradients
    np.testing.assert_allclose(
        x_ours.grad.data,
        to_numpy(x_torch.grad.data),
        rtol=1e-6,
        atol=1e-8
    )

    # Weight gradients
    np.testing.assert_allclose(
        ours.weight.grad.data,
        to_numpy(reference.weight.grad),
        rtol=1e-6,
        atol=1e-8
    )

    # Bias gradients
    if bias:
        np.testing.assert_allclose(
            ours.bias.grad.data,
            to_numpy(reference.bias.grad),
            rtol=1e-6,
            atol=1e-8
        )


# --------------------------------------------------
# 5. Higher-dimensional batch inputs
# --------------------------------------------------

@pytest.mark.parametrize(
    "input_shape,in_features,out_features",
    [
        ((2, 3, 4), 4, 5),
        ((2, 3, 4, 6), 6, 8),
        ((2, 3, 5, 7), 7, 3),
    ]
)
def test_linear_higher_dimensional_input(
    input_shape,
    in_features,
    out_features
):
    ours, reference = create_matching_layers(
        in_features,
        out_features
    )

    x_data = np.random.randn(*input_shape)

    x_ours = Tensor(x_data)
    x_torch = torch.tensor(x_data, dtype=DTYPE)

    output_ours = ours(x_ours)
    output_torch = reference(x_torch)

    assert output_ours.shape() == tuple(output_torch.shape)

    np.testing.assert_allclose(
        output_ours.data,
        to_numpy(output_torch),
        rtol=1e-7,
        atol=1e-9
    )


# --------------------------------------------------
# 6. Representation
# --------------------------------------------------

def test_linear_repr():
    layer = Linear(3, 5)

    assert repr(layer) == (
        "Linear(in_features=3, out_features=5)"
    )
