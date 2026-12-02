
# tests/test_nn_init.py

import numpy as np
import pytest

from deep_build.tensor import Tensor
from deep_build.nn import init


# ==================================================
# Helpers
# ==================================================

def make_tensor(shape=(128, 256), fill_value=99.0):
    return Tensor(np.full(shape, fill_value, dtype=np.float64))


def get_fans(tensor):
    fan_out, fan_in = tensor.shape()
    return fan_in, fan_out


def assert_finite(tensor):
    assert np.isfinite(tensor.numpy()).all()


def assert_mean_close(data, expected_mean, expected_std, sigma=5.0):
    tolerance = sigma * expected_std / np.sqrt(data.size)
    assert abs(data.mean() - expected_mean) < tolerance


def assert_std_close(data, expected_std, rtol=0.025):
    assert abs(data.std() - expected_std) < rtol * expected_std


# ==================================================
# 1. Constant initializers
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (2, 3),
        (32, 64),
        (128, 256),
        (512, 512),
    ],
)
def test_zeros_(shape):
    tensor = make_tensor(shape)
    init.zeros_(tensor)

    assert tensor.shape() == shape
    assert np.all(tensor.numpy() == 0)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (2, 3),
        (32, 64),
        (128, 256),
        (512, 512),
    ],
)
def test_ones_(shape):
    tensor = make_tensor(shape)
    init.ones_(tensor)

    assert tensor.shape() == shape
    assert np.all(tensor.numpy() == 1)


# ==================================================
# 2. In-place behavior
# ==================================================

@pytest.mark.parametrize(
    "initializer",
    [
        lambda t: init.zeros_(t),
        lambda t: init.ones_(t),
        lambda t: init.normal_(t, random_state=42),
        lambda t: init.uniform_(t, random_state=42),
        lambda t: init.xavier_uniform_(t, random_state=42),
        lambda t: init.xavier_normal_(t, random_state=42),
        lambda t: init.kaiming_uniform_(t, random_state=42),
        lambda t: init.kaiming_normal_(t, random_state=42),
    ],
)
def test_initializers_preserve_tensor_and_data_identity(initializer):
    tensor = make_tensor()

    tensor_id = id(tensor)
    data_id = id(tensor.data)

    initializer(tensor)

    assert id(tensor) == tensor_id
    assert id(tensor.data) == data_id
    assert tensor.shape() == (128, 256)
    assert not np.all(tensor.numpy() == 99.0)


# ==================================================
# 3. Normal distribution
# ==================================================

@pytest.mark.parametrize(
    "mean,std",
    [
        (0.0, 1.0),
        (2.0, 0.5),
        (-3.0, 2.0),
        (10.0, 0.1),
    ],
)
def test_normal_distribution_statistics(mean, std):
    tensor = make_tensor((500, 500))

    init.normal_(
        tensor,
        mean=mean,
        std=std,
        random_state=42,
    )

    data = tensor.numpy()

    assert_finite(tensor)
    assert_mean_close(data, mean, std)
    assert_std_close(data, std)


def test_normal_reproducibility():
    t1 = make_tensor((100, 100))
    t2 = make_tensor((100, 100))

    init.normal_(t1, random_state=123)
    init.normal_(t2, random_state=123)

    np.testing.assert_array_equal(t1.numpy(), t2.numpy())


def test_normal_different_seeds():
    t1 = make_tensor((100, 100))
    t2 = make_tensor((100, 100))

    init.normal_(t1, random_state=42)
    init.normal_(t2, random_state=43)

    assert not np.array_equal(t1.numpy(), t2.numpy())


def test_normal_random_state_none():
    tensor = make_tensor((500, 500))

    init.normal_(tensor, random_state=None)

    assert_finite(tensor)


# ==================================================
# 4. Uniform distribution
# ==================================================

@pytest.mark.parametrize(
    "low,high",
    [
        (-1.0, 1.0),
        (0.0, 1.0),
        (-5.0, 5.0),
        (10.0, 20.0),
    ],
)
def test_uniform_distribution_statistics(low, high):
    tensor = make_tensor((500, 500))

    init.uniform_(
        tensor,
        low=low,
        high=high,
        random_state=42,
    )

    data = tensor.numpy()

    expected_mean = (low + high) / 2
    expected_std = (high - low) / np.sqrt(12)

    assert_finite(tensor)
    assert data.min() >= low
    assert data.max() < high

    assert_mean_close(data, expected_mean, expected_std)
    assert_std_close(data, expected_std)


def test_uniform_reproducibility():
    t1 = make_tensor((100, 100))
    t2 = make_tensor((100, 100))

    init.uniform_(t1, random_state=123)
    init.uniform_(t2, random_state=123)

    np.testing.assert_array_equal(t1.numpy(), t2.numpy())


def test_uniform_different_seeds():
    t1 = make_tensor((100, 100))
    t2 = make_tensor((100, 100))

    init.uniform_(t1, random_state=42)
    init.uniform_(t2, random_state=43)

    assert not np.array_equal(t1.numpy(), t2.numpy())


def test_uniform_random_state_none():
    tensor = make_tensor((500, 500))

    init.uniform_(tensor, random_state=None)

    assert_finite(tensor)


# ==================================================
# 5. Xavier uniform: formula and bounds
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [
        (4, 4),
        (16, 32),
        (128, 256),
        (512, 512),
    ],
)
@pytest.mark.parametrize("gain", [0.5, 1.0, 2.0])
def test_xavier_uniform_bounds(shape, gain):
    tensor = make_tensor(shape)
    fan_in, fan_out = get_fans(tensor)

    init.xavier_uniform_(
        tensor,
        gain=gain,
        random_state=42,
    )

    data = tensor.numpy()

    bound = gain * np.sqrt(6.0 / (fan_in + fan_out))

    assert_finite(tensor)
    assert data.min() >= -bound
    assert data.max() <= bound


# ==================================================
# 6. Xavier uniform: statistical properties
# ==================================================

@pytest.mark.parametrize("gain", [0.5, 1.0, 2.0])
def test_xavier_uniform_statistics(gain):
    tensor = make_tensor((500, 500))
    fan_in, fan_out = get_fans(tensor)

    init.xavier_uniform_(
        tensor,
        gain=gain,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain * np.sqrt(
        2.0 / (fan_in + fan_out)
    )

    assert_mean_close(data, 0.0, expected_std)
    assert_std_close(data, expected_std)


def test_xavier_uniform_reproducibility():
    t1 = make_tensor()
    t2 = make_tensor()

    init.xavier_uniform_(t1, random_state=123)
    init.xavier_uniform_(t2, random_state=123)

    np.testing.assert_array_equal(t1.numpy(), t2.numpy())


# ==================================================
# 7. Xavier normal: formula and statistics
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [
        (4, 4),
        (16, 32),
        (128, 256),
        (512, 512),
    ],
)
@pytest.mark.parametrize("gain", [0.5, 1.0, 2.0])
def test_xavier_normal(shape, gain):
    tensor = make_tensor(shape)
    fan_in, fan_out = get_fans(tensor)

    init.xavier_normal_(
        tensor,
        gain=gain,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain * np.sqrt(
        2.0 / (fan_in + fan_out)
    )

    assert_finite(tensor)

    # Small tensors: only check finiteness.
    # Statistical checks are done separately on large tensors.


@pytest.mark.parametrize("gain", [0.5, 1.0, 2.0])
def test_xavier_normal_statistics(gain):
    tensor = make_tensor((500, 500))
    fan_in, fan_out = get_fans(tensor)

    init.xavier_normal_(
        tensor,
        gain=gain,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain * np.sqrt(
        2.0 / (fan_in + fan_out)
    )

    assert_mean_close(data, 0.0, expected_std)
    assert_std_close(data, expected_std)


def test_xavier_normal_reproducibility():
    t1 = make_tensor()
    t2 = make_tensor()

    init.xavier_normal_(t1, random_state=123)
    init.xavier_normal_(t2, random_state=123)

    np.testing.assert_array_equal(t1.numpy(), t2.numpy())


# ==================================================
# 8. Kaiming uniform: formula and bounds
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [
        (4, 4),
        (16, 32),
        (128, 256),
        (512, 512),
    ],
)
@pytest.mark.parametrize("mode", ["fan_in", "fan_out"])
@pytest.mark.parametrize("gain", [0.5, 1.0, np.sqrt(2.0)])
def test_kaiming_uniform_bounds(shape, mode, gain):
    tensor = make_tensor(shape)
    fan_in, fan_out = get_fans(tensor)

    fan = fan_in if mode == "fan_in" else fan_out

    init.kaiming_uniform_(
        tensor,
        gain=gain,
        mode=mode,
        non_linearity=None,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain / np.sqrt(fan)
    bound = np.sqrt(3.0) * expected_std

    assert_finite(tensor)
    assert data.min() >= -bound
    assert data.max() <= bound


# ==================================================
# 9. Kaiming uniform: statistical properties
# ==================================================

@pytest.mark.parametrize("mode", ["fan_in", "fan_out"])
@pytest.mark.parametrize("gain", [0.5, 1.0, np.sqrt(2.0)])
def test_kaiming_uniform_statistics(mode, gain):
    tensor = make_tensor((500, 500))
    fan_in, fan_out = get_fans(tensor)

    fan = fan_in if mode == "fan_in" else fan_out

    init.kaiming_uniform_(
        tensor,
        gain=gain,
        mode=mode,
        non_linearity=None,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain / np.sqrt(fan)

    assert_mean_close(data, 0.0, expected_std)
    assert_std_close(data, expected_std)


def test_kaiming_uniform_reproducibility():
    t1 = make_tensor()
    t2 = make_tensor()

    init.kaiming_uniform_(t1, random_state=123)
    init.kaiming_uniform_(t2, random_state=123)

    np.testing.assert_array_equal(t1.numpy(), t2.numpy())


# ==================================================
# 10. Kaiming normal: formula and statistics
# ==================================================

@pytest.mark.parametrize(
    "shape",
    [
        (4, 4),
        (16, 32),
        (128, 256),
        (512, 512),
    ],
)
@pytest.mark.parametrize("mode", ["fan_in", "fan_out"])
@pytest.mark.parametrize("gain", [0.5, 1.0, np.sqrt(2.0)])
def test_kaiming_normal(shape, mode, gain):
    tensor = make_tensor(shape)
    fan_in, fan_out = get_fans(tensor)

    fan = fan_in if mode == "fan_in" else fan_out

    init.kaiming_normal_(
        tensor,
        gain=gain,
        mode=mode,
        non_linearity=None,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain / np.sqrt(fan)

    assert_finite(tensor)


@pytest.mark.parametrize("mode", ["fan_in", "fan_out"])
@pytest.mark.parametrize("gain", [0.5, 1.0, np.sqrt(2.0)])
def test_kaiming_normal_statistics(mode, gain):
    tensor = make_tensor((500, 500))
    fan_in, fan_out = get_fans(tensor)

    fan = fan_in if mode == "fan_in" else fan_out

    init.kaiming_normal_(
        tensor,
        gain=gain,
        mode=mode,
        non_linearity=None,
        random_state=42,
    )

    data = tensor.numpy()

    expected_std = gain / np.sqrt(fan)

    assert_mean_close(data, 0.0, expected_std)
    assert_std_close(data, expected_std)


def test_kaiming_normal_reproducibility():
    t1 = make_tensor()
    t2 = make_tensor()

    init.kaiming_normal_(t1, random_state=123)
    init.kaiming_normal_(t2, random_state=123)

    np.testing.assert_array_equal(t1.numpy(), t2.numpy())


# ==================================================
# 11. Automatic nonlinearity gain
# ==================================================

@pytest.mark.parametrize(
    "non_linearity,expected_gain",
    [
        ("linear", 1.0),
        ("sigmoid", 1.0),
        ("tanh", 5.0 / 3.0),
        ("relu", np.sqrt(2.0)),
    ],
)
@pytest.mark.parametrize("initializer", ["normal", "uniform"])
def test_kaiming_automatic_gain(non_linearity, expected_gain, initializer):
    tensor = make_tensor((500, 500))
    fan_in, _ = get_fans(tensor)

    if initializer == "normal":
        init.kaiming_normal_(
            tensor,
            non_linearity=non_linearity,
            mode="fan_in",
            random_state=42,
        )
    else:
        init.kaiming_uniform_(
            tensor,
            non_linearity=non_linearity,
            mode="fan_in",
            random_state=42,
        )

    data = tensor.numpy()
    expected_std = expected_gain / np.sqrt(fan_in)

    assert_mean_close(data, 0.0, expected_std)
    assert_std_close(data, expected_std)


# ==================================================
# 12. Invalid arguments
# ==================================================

@pytest.mark.parametrize("std", [-1.0, -0.1])
def test_normal_rejects_negative_std(std):
    tensor = make_tensor()

    with pytest.raises((ValueError, TypeError)):
        init.normal_(tensor, std=std)


def test_uniform_rejects_invalid_bounds():
    tensor = make_tensor()

    with pytest.raises((ValueError, TypeError)):
        init.uniform_(tensor, low=2.0, high=1.0)


@pytest.mark.parametrize("mode", ["invalid", "input", "output"])
def test_kaiming_rejects_invalid_mode(mode):
    tensor = make_tensor()

    with pytest.raises((ValueError, TypeError)):
        init.kaiming_normal_(
            tensor,
            mode=mode,
            random_state=42,
        )


@pytest.mark.parametrize(
    "non_linearity",
    ["invalid", "softmax", "unknown"],
)
def test_kaiming_rejects_invalid_nonlinearity(non_linearity):
    tensor = make_tensor()

    with pytest.raises((ValueError, TypeError)):
        init.kaiming_normal_(
            tensor,
            non_linearity=non_linearity,
            random_state=42,
        )


# ==================================================
# 13. Unsupported dimensions
# ==================================================

@pytest.mark.parametrize(
    "initializer",
    [
        init.xavier_uniform_,
        init.xavier_normal_,
        init.kaiming_uniform_,
        init.kaiming_normal_,
    ],
)
@pytest.mark.parametrize("shape", [(10,), (2, 3, 4), (2, 3, 4, 5)])
def test_fan_initializers_reject_non_2d(initializer, shape):
    tensor = Tensor(np.ones(shape, dtype=np.float64))

    with pytest.raises(ValueError):
        initializer(tensor, random_state=42)


# ==================================================
# 14. Large tensor stress tests
# ==================================================

@pytest.mark.parametrize(
    "initializer",
    [
        lambda t: init.normal_(t, random_state=42),
        lambda t: init.uniform_(t, random_state=42),
        lambda t: init.xavier_uniform_(t, random_state=42),
        lambda t: init.xavier_normal_(t, random_state=42),
        lambda t: init.kaiming_uniform_(t, random_state=42),
        lambda t: init.kaiming_normal_(t, random_state=42),
    ],
)
def test_large_tensor_initialization(initializer):
    tensor = make_tensor((1024, 1024))

    initializer(tensor)

    data = tensor.numpy()

    assert data.shape == (1024, 1024)
    assert np.isfinite(data).all()
    assert not np.all(data == 99.0)
