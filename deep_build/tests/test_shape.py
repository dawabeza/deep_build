
import numpy as np
import pytest
import torch

from deep_build.tensor import Tensor


# =========================================================
# Helpers
# =========================================================

def assert_forward(actual, expected, atol=1e-7, rtol=1e-7):
    np.testing.assert_allclose(
        actual.data,
        expected.detach().cpu().numpy(),
        atol=atol,
        rtol=rtol,
    )


def assert_gradient(actual, expected, atol=1e-7, rtol=1e-7):
    assert actual.grad is not None

    np.testing.assert_allclose(
        actual.grad.data,
        expected.grad.detach().cpu().numpy(),
        atol=atol,
        rtol=rtol,
    )


def check_operation(data, numpy_operation, torch_operation):
    data = np.asarray(data, dtype=np.float64)

    actual = Tensor(data, requires_grad=True)
    expected = torch.tensor(
        data,
        dtype=torch.float64,
        requires_grad=True,
    )

    actual_out = numpy_operation(actual)
    expected_out = torch_operation(expected)

    assert_forward(actual_out, expected_out)

    rng = np.random.default_rng(123)
    weights = rng.normal(size=actual_out.data.shape)

    actual_loss = (actual_out * Tensor(weights)).sum()
    expected_loss = (
        expected_out * torch.tensor(weights, dtype=torch.float64)
    ).sum()

    actual_loss.backward()
    expected_loss.backward()

    assert_gradient(actual, expected)


def random_data(shape, seed=42):
    return np.random.default_rng(seed).normal(size=shape)


# =========================================================
# 1. RESHAPE
# =========================================================

@pytest.mark.parametrize(
    "input_shape,target_shape",
    [
        ((12,), (3, 4)),
        ((12,), (2, 2, 3)),
        ((2, 3, 4), (24,)),
        ((2, 3, 4), (6, 4)),
        ((2, 3, 4), (2, 12)),
        ((2, 3, 4), (4, 6)),
        ((2, 3, 4), (1, 2, 3, 4)),
        ((1, 2, 3, 4), (2, 3, 4)),
        ((2, 3, 4), (-1, 4)),
        ((2, 3, 4), (2, -1)),
        ((2, 3, 4), (2, -1, 2)),
        ((2, 3, 4, 5), (6, 20)),
        ((2, 3, 4, 5), (2, 3, 20)),
    ],
)
def test_reshape(input_shape, target_shape):
    data = random_data(input_shape)

    check_operation(
        data,
        lambda x: x.reshape(target_shape),
        lambda x: x.reshape(target_shape),
    )


def test_reshape_scalar_to_vector():
    data = np.array(5.0)

    check_operation(
        data,
        lambda x: x.reshape((1,)),
        lambda x: x.reshape((1,)),
    )


def test_reshape_vector_to_scalar():
    data = np.array([5.0])

    check_operation(
        data,
        lambda x: x.reshape(()),
        lambda x: x.reshape(()),
    )


def test_reshape_preserves_element_order():
    data = np.arange(24).reshape(2, 3, 4)

    x = Tensor(data)
    result = x.reshape((4, 6))

    np.testing.assert_array_equal(
        result.data,
        data.reshape(4, 6),
    )


# =========================================================
# 2. VIEW
# =========================================================

@pytest.mark.parametrize(
    "input_shape,target_shape",
    [
        ((12,), (3, 4)),
        ((12,), (2, 2, 3)),
        ((2, 3, 4), (24,)),
        ((2, 3, 4), (6, 4)),
        ((2, 3, 4), (2, 12)),
        ((2, 3, 4), (-1, 4)),
        ((2, 3, 4), (2, -1)),
        ((2, 3, 4, 5), (6, 20)),
    ],
)
def test_view(input_shape, target_shape):
    data = random_data(input_shape)

    check_operation(
        data,
        lambda x: x.view(target_shape),
        lambda x: x.view(target_shape),
    )


# =========================================================
# 3. SQUEEZE
# =========================================================

@pytest.mark.parametrize(
    "input_shape,dim",
    [
        ((1, 3, 1, 4), None),
        ((1, 3, 1, 4), 0),
        ((1, 3, 1, 4), 2),
        ((1, 1, 3, 4), (0, 1)),
        ((1, 3, 1, 4), -2),
        ((1, 3, 1, 4), -4),
        ((1, 1, 1), None),
        ((1,), None),
        ((2, 1, 3, 1, 4), None),
        ((1, 2, 1, 3, 1), (0, 2, 4)),
    ],
)
def test_squeeze(input_shape, dim):
    data = random_data(input_shape)

    check_operation(
        data,
        lambda x: x.squeeze(dim),
        lambda x: expected_squeeze(x, dim),
    )


def expected_squeeze(x, dim):
    if dim is None:
        return torch.squeeze(x)

    if isinstance(dim, tuple):
        normalized = sorted(
            [d % x.ndim for d in dim],
            reverse=True,
        )

        for d in normalized:
            x = torch.squeeze(x, dim=d)

        return x

    return torch.squeeze(x, dim=dim)


def test_squeeze_no_singleton_dimension():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.squeeze(),
        lambda x: torch.squeeze(x),
    )


# =========================================================
# 4. UNSQUEEZE
# =========================================================

@pytest.mark.parametrize(
    "input_shape,dim",
    [
        ((3, 4), 0),
        ((3, 4), 1),
        ((3, 4), 2),
        ((3, 4), -1),
        ((3, 4), -2),
        ((4,), 0),
        ((4,), 1),
        ((4,), -1),
        ((2, 3, 4), 0),
        ((2, 3, 4), 2),
        ((2, 3, 4), 3),
        ((2, 3, 4), -1),
        ((2, 3, 4), -4),
    ],
)
def test_unsqueeze(input_shape, dim):
    data = random_data(input_shape)

    check_operation(
        data,
        lambda x: x.unsqueeze(dim),
        lambda x: torch.unsqueeze(x, dim),
    )


def test_unsqueeze_multiple_times():
    data = random_data((3, 4))

    check_operation(
        data,
        lambda x: x.unsqueeze(0).unsqueeze(-1).unsqueeze(2),
        lambda x: x.unsqueeze(0).unsqueeze(-1).unsqueeze(2),
    )


# =========================================================
# 5. TRANSPOSE
# =========================================================

@pytest.mark.parametrize(
    "input_shape,dim1,dim2",
    [
        ((2, 3), 0, 1),
        ((2, 3), 1, 0),
        ((2, 3, 4), 0, 1),
        ((2, 3, 4), 0, 2),
        ((2, 3, 4), 1, 2),
        ((2, 3, 4), 2, 0),
        ((2, 3, 4), -1, -2),
        ((2, 3, 4), -3, -1),
        ((2, 3, 4, 5), 0, 3),
        ((2, 3, 4, 5), 1, 2),
        ((2, 3, 4, 5), -1, -4),
        ((2, 3, 4, 5, 6), 1, 4),
    ],
)
def test_transpose(input_shape, dim1, dim2):
    data = random_data(input_shape)

    check_operation(
        data,
        lambda x: x.transpose(dim1, dim2),
        lambda x: x.transpose(dim1, dim2),
    )


def test_transpose_same_dimension():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.transpose(1, 1),
        lambda x: x.transpose(1, 1),
    )


def test_transpose_twice_returns_original():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.transpose(0, 2).transpose(0, 2),
        lambda x: x.transpose(0, 2).transpose(0, 2),
    )


# =========================================================
# 6. PERMUTE
# =========================================================

@pytest.mark.parametrize(
    "input_shape,dims",
    [
        ((2, 3), (1, 0)),
        ((2, 3, 4), (0, 1, 2)),
        ((2, 3, 4), (2, 1, 0)),
        ((2, 3, 4), (1, 0, 2)),
        ((2, 3, 4), (2, 0, 1)),
        ((2, 3, 4), (1, 2, 0)),
        ((2, 3, 4), (0, 2, 1)),
        ((2, 3, 4), (-1, -2, -3)),
        ((2, 3, 4, 5), (3, 2, 1, 0)),
        ((2, 3, 4, 5), (0, 2, 3, 1)),
        ((2, 3, 4, 5), (1, 3, 0, 2)),
        ((2, 3, 4, 5, 6), (4, 2, 0, 3, 1)),
    ],
)
def test_permute(input_shape, dims):
    data = random_data(input_shape)

    check_operation(
        data,
        lambda x: x.permute(dims),
        lambda x: x.permute(dims),
    )


def test_permute_identity():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.permute((0, 1, 2)),
        lambda x: x.permute(0, 1, 2),
    )


def test_permute_inverse():
    data = random_data((2, 3, 4, 5))

    dims = (2, 0, 3, 1)
    inverse = tuple(np.argsort(dims))

    check_operation(
        data,
        lambda x: x.permute(dims).permute(inverse),
        lambda x: x.permute(dims).permute(inverse),
    )


# =========================================================
# 7. COMPOSITION
# =========================================================

def test_reshape_then_transpose():
    data = random_data((24,))

    check_operation(
        data,
        lambda x: x.reshape((2, 3, 4)).transpose(0, 2),
        lambda x: x.reshape((2, 3, 4)).transpose(0, 2),
    )


def test_transpose_then_reshape():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.transpose(0, 2).reshape((8, 3)),
        lambda x: x.transpose(0, 2).reshape((8, 3)),
    )


def test_permute_then_reshape():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.permute((2, 0, 1)).reshape((4, 6)),
        lambda x: x.permute(2, 0, 1).reshape(4, 6),
    )


def test_unsqueeze_then_squeeze():
    data = random_data((2, 3))

    check_operation(
        data,
        lambda x: x.unsqueeze(0).unsqueeze(-1).squeeze(0).squeeze(-1),
        lambda x: x.unsqueeze(0).unsqueeze(-1).squeeze(0).squeeze(-1),
    )


def test_multiple_transposes():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.transpose(0, 1).transpose(1, 2),
        lambda x: x.transpose(0, 1).transpose(1, 2),
    )


def test_complex_shape_graph():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: (
            x.permute((2, 0, 1))
            .reshape((4, 6))
            .unsqueeze(0)
            .transpose(0, 1)
        ),
        lambda x: (
            x.permute((2, 0, 1))
            .reshape(4, 6)
            .unsqueeze(0)
            .transpose(0, 1)
        ),
    )


# =========================================================
# 8. SHARED SUBGRAPHS
# =========================================================

def test_shared_shape_intermediate():
    data = random_data((2, 3))

    actual = Tensor(data, requires_grad=True)
    expected = torch.tensor(data, dtype=torch.float64, requires_grad=True)

    actual_shared = actual.transpose(0, 1)
    expected_shared = expected.transpose(0, 1)

    actual_out = actual_shared.reshape((6,)) + actual_shared.reshape((6,))
    expected_out = (
        expected_shared.reshape(6)
        + expected_shared.reshape(6)
    )

    actual_loss = (actual_out ** 2).sum()
    expected_loss = (expected_out ** 2).sum()

    actual_loss.backward()
    expected_loss.backward()

    assert_gradient(actual, expected)


def test_multiple_shape_paths_to_same_tensor():
    data = random_data((2, 3, 4))

    actual = Tensor(data, requires_grad=True)
    expected = torch.tensor(data, dtype=torch.float64, requires_grad=True)

    actual_a = actual.reshape((6, 4))
    actual_b = actual.transpose(0, 2).reshape((8, 3))

    expected_a = expected.reshape(6, 4)
    expected_b = expected.transpose(0, 2).reshape(8, 3)

    actual_loss = (actual_a ** 2).sum() + (actual_b ** 2).sum()
    expected_loss = (expected_a ** 2).sum() + (expected_b ** 2).sum()

    actual_loss.backward()
    expected_loss.backward()

    assert_gradient(actual, expected)


# =========================================================
# 9. ARITHMETIC + SHAPE COMBINATIONS
# =========================================================

def test_shape_with_arithmetic():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: (x.transpose(0, 2).reshape((8, 3)) * 2 + 1),
        lambda x: (x.transpose(0, 2).reshape(8, 3) * 2 + 1),
    )


def test_shape_with_reductions():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: x.permute((2, 0, 1)).reshape((4, 6)).mean(dim=1),
        lambda x: x.permute(2, 0, 1).reshape(4, 6).mean(dim=1),
    )


def test_shape_with_power_and_sum():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: (x.transpose(0, 2).reshape((8, 3)) ** 3).sum(),
        lambda x: (x.transpose(0, 2).reshape(8, 3) ** 3).sum(),
    )


# =========================================================
# 10. RANDOMIZED PERMUTATIONS
# =========================================================

@pytest.mark.parametrize(
    "shape",
    [
        (2, 3),
        (2, 3, 4),
        (2, 3, 4, 5),
        (2, 3, 4, 5, 6),
        (1, 2, 3, 1, 4),
    ],
)
@pytest.mark.parametrize("seed", range(10))
def test_randomized_permute_inverse(shape, seed):
    rng = np.random.default_rng(seed)

    data = rng.normal(size=shape)
    dims = tuple(rng.permutation(len(shape)))
    inverse = tuple(np.argsort(dims))

    check_operation(
        data,
        lambda x: x.permute(dims).permute(inverse),
        lambda x: x.permute(dims).permute(inverse),
    )


@pytest.mark.parametrize(
    "shape",
    [
        (2, 3),
        (2, 3, 4),
        (2, 3, 4, 5),
        (2, 3, 4, 5, 6),
    ],
)
@pytest.mark.parametrize("seed", range(10))
def test_randomized_transpose_inverse(shape, seed):
    rng = np.random.default_rng(seed)

    data = rng.normal(size=shape)

    dim1, dim2 = rng.choice(len(shape), size=2, replace=False)

    check_operation(
        data,
        lambda x: x.transpose(int(dim1), int(dim2)).transpose(int(dim1), int(dim2)),
        lambda x: x.transpose(int(dim1), int(dim2)).transpose(int(dim1), int(dim2)),
    )


# =========================================================
# 11. DEEP COMPUTATIONAL GRAPHS
# =========================================================

@pytest.mark.parametrize("depth", [10, 50, 100, 250, 500])
def test_deep_shape_graph(depth):
    data = random_data((2, 3, 4))

    actual = Tensor(data, requires_grad=True)
    expected = torch.tensor(data, dtype=torch.float64, requires_grad=True)

    actual_out = actual
    expected_out = expected

    for _ in range(depth):
        actual_out = actual_out.transpose(0, 1).transpose(0, 1)
        expected_out = expected_out.transpose(0, 1).transpose(0, 1)

    actual_loss = (actual_out ** 2).sum()
    expected_loss = (expected_out ** 2).sum()

    actual_loss.backward()
    expected_loss.backward()

    assert_gradient(actual, expected)


# =========================================================
# 12. LARGE TENSOR SHAPE TEST
# =========================================================

@pytest.mark.parametrize(
    "shape,dims",
    [
        ((32, 64, 128), (2, 0, 1)),
        ((16, 32, 64, 8), (3, 1, 0, 2)),
        ((8, 16, 32, 64), (2, 3, 0, 1)),
    ],
)
def test_large_permute(shape, dims):
    data = random_data(shape)

    check_operation(
        data,
        lambda x: x.permute(dims),
        lambda x: x.permute(dims),
    )


# =========================================================
# 13. GRADIENTS MUST PRESERVE ORIGINAL SHAPE
# =========================================================

@pytest.mark.parametrize(
    "shape",
    [
        (5,),
        (2, 3),
        (2, 3, 4),
        (2, 3, 4, 5),
        (1, 2, 1, 3, 4),
    ],
)
def test_gradient_shape_matches_input(shape):
    data = random_data(shape)

    x = Tensor(data, requires_grad=True)

    out = x.transpose(0, -1).sum()
    out.backward()

    assert x.grad.data.shape == x.data.shape


# =========================================================
# 14. REPEATED USE OF SHAPE OPERATIONS
# =========================================================

def test_repeated_reshape_chain():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: (
            x.reshape((6, 4))
            .reshape((2, 3, 4))
            .reshape((24,))
            .reshape((2, 3, 4))
        ),
        lambda x: (
            x.reshape(6, 4)
            .reshape(2, 3, 4)
            .reshape(24)
            .reshape(2, 3, 4)
        ),
    )


def test_repeated_permute_chain():
    data = random_data((2, 3, 4))

    check_operation(
        data,
        lambda x: (
            x.permute((2, 0, 1))
            .permute((1, 2, 0))
            .permute((2, 0, 1))
        ),
        lambda x: (
            x.permute(2, 0, 1)
            .permute(1, 2, 0)
            .permute(2, 0, 1)
        ),
    )
