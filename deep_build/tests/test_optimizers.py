
import copy

import numpy as np
import pytest
import torch

from deep_build.tensor import Tensor
from deep_build.nn.parameter import Parameter
from deep_build.nn.optimizers import SGD, Adam, AdamW


# ============================================================
# Helpers
# ============================================================

def make_parameter_pair(data):
    """
    Create matching deep_build and PyTorch parameters.
    """
    data = np.asarray(data, dtype=np.float64)

    db_param = Parameter(data.copy())

    torch_param = torch.nn.Parameter(
        torch.tensor(data.copy(), dtype=torch.float64)
    )

    return db_param, torch_param


def set_grads(db_param, torch_param, grad):
    """
    Assign the same manually specified gradient to both parameters.
    """
    grad = np.asarray(grad, dtype=np.float64)

    db_param.grad = Tensor(grad.copy())
    torch_param.grad = torch.tensor(
        grad.copy(), dtype=torch.float64
    )


def assert_parameters_close(db_param, torch_param, atol=1e-9):
    np.testing.assert_allclose(
        db_param.data,
        torch_param.detach().numpy(),
        rtol=1e-7,
        atol=atol,
    )


def snapshot_value(value):
    """
    Convert optimizer state values into independently copied values.
    Handles Tensor, NumPy arrays, dictionaries, and scalars.
    """
    if isinstance(value, Tensor):
        return value.numpy().copy()

    if isinstance(value, np.ndarray):
        return value.copy()

    if isinstance(value, dict):
        return {
            key: snapshot_value(item)
            for key, item in value.items()
        }

    return copy.deepcopy(value)


def assert_state_equal(actual, expected):
    """
    Recursively compare optimizer state snapshots.
    """
    assert actual.keys() == expected.keys()

    for key in actual:
        a = actual[key]
        b = expected[key]

        if isinstance(a, dict):
            assert isinstance(b, dict)
            assert_state_equal(a, b)

        elif isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b)

        else:
            assert a == b


# ============================================================
# SGD
# ============================================================

class TestSGD:

    def test_basic_update(self):
        db_param, torch_param = make_parameter_pair([1.0, 2.0, 3.0])

        db_optimizer = SGD([
            {"params": [db_param], "lr": 0.1}
        ])

        torch_optimizer = torch.optim.SGD(
            [{"params": [torch_param], "lr": 0.1}]
        )

        grad = [0.5, -0.3, 0.2]
        set_grads(db_param, torch_param, grad)

        db_optimizer.step()
        torch_optimizer.step()

        assert_parameters_close(db_param, torch_param)

    def test_multiple_steps_with_momentum(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = SGD([
            {
                "params": [db_param],
                "lr": 0.01,
                "momentum": 0.9,
            }
        ])

        torch_optimizer = torch.optim.SGD(
            [
                {
                    "params": [torch_param],
                    "lr": 0.01,
                    "momentum": 0.9,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
            [0.1, -0.2, 0.3],
            [0.4, 0.2, -0.4],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_nesterov(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = SGD([
            {
                "params": [db_param],
                "lr": 0.01,
                "momentum": 0.9,
                "nesterov": True,
            }
        ])

        torch_optimizer = torch.optim.SGD(
            [
                {
                    "params": [torch_param],
                    "lr": 0.01,
                    "momentum": 0.9,
                    "nesterov": True,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
            [0.1, -0.2, 0.3],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_weight_decay(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = SGD([
            {
                "params": [db_param],
                "lr": 0.01,
                "weight_decay": 0.1,
            }
        ])

        torch_optimizer = torch.optim.SGD(
            [
                {
                    "params": [torch_param],
                    "lr": 0.01,
                    "weight_decay": 0.1,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_nesterov_with_weight_decay(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = SGD([
            {
                "params": [db_param],
                "lr": 0.01,
                "momentum": 0.9,
                "nesterov": True,
                "weight_decay": 0.1,
            }
        ])

        torch_optimizer = torch.optim.SGD(
            [
                {
                    "params": [torch_param],
                    "lr": 0.01,
                    "momentum": 0.9,
                    "nesterov": True,
                    "weight_decay": 0.1,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_dampening(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = SGD([
            {
                "params": [db_param],
                "lr": 0.01,
                "momentum": 0.9,
                "dampening": 0.2,
            }
        ])

        torch_optimizer = torch.optim.SGD(
            [
                {
                    "params": [torch_param],
                    "lr": 0.01,
                    "momentum": 0.9,
                    "dampening": 0.2,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
            [0.1, -0.2, 0.3],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)


# ============================================================
# Adam
# ============================================================

class TestAdam:

    def test_first_step(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = Adam([
            {"params": [db_param], "lr": 0.001}
        ])

        torch_optimizer = torch.optim.Adam(
            [{"params": [torch_param], "lr": 0.001}]
        )

        grad = [0.5, -0.3, 0.2]
        set_grads(db_param, torch_param, grad)

        db_optimizer.step()
        torch_optimizer.step()

        assert_parameters_close(db_param, torch_param)

    def test_multiple_steps_bias_correction(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = Adam([
            {"params": [db_param], "lr": 0.001}
        ])

        torch_optimizer = torch.optim.Adam(
            [{"params": [torch_param], "lr": 0.001}]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
            [0.1, -0.2, 0.3],
            [0.4, 0.2, -0.4],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_weight_decay(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = Adam([
            {
                "params": [db_param],
                "lr": 0.001,
                "weight_decay": 0.1,
            }
        ])

        torch_optimizer = torch.optim.Adam(
            [
                {
                    "params": [torch_param],
                    "lr": 0.001,
                    "weight_decay": 0.1,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_custom_betas_and_epsilon(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = Adam([
            {
                "params": [db_param],
                "lr": 0.002,
                "betas": (0.8, 0.95),
                "eps": 1e-7,
            }
        ])

        torch_optimizer = torch.optim.Adam(
            [
                {
                    "params": [torch_param],
                    "lr": 0.002,
                    "betas": (0.8, 0.95),
                    "eps": 1e-7,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
            [0.1, -0.2, 0.3],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)


# ============================================================
# AdamW
# ============================================================

class TestAdamW:

    def test_first_step(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = AdamW([
            {"params": [db_param], "lr": 0.001}
        ])

        torch_optimizer = torch.optim.AdamW(
            [{"params": [torch_param], "lr": 0.001}]
        )

        grad = [0.5, -0.3, 0.2]
        set_grads(db_param, torch_param, grad)

        db_optimizer.step()
        torch_optimizer.step()

        assert_parameters_close(db_param, torch_param)

    def test_multiple_steps(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = AdamW([
            {
                "params": [db_param],
                "lr": 0.001,
                "weight_decay": 0.1,
            }
        ])

        torch_optimizer = torch.optim.AdamW(
            [
                {
                    "params": [torch_param],
                    "lr": 0.001,
                    "weight_decay": 0.1,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
            [0.1, -0.2, 0.3],
            [0.4, 0.2, -0.4],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)

    def test_zero_weight_decay(self):
        db_param, torch_param = make_parameter_pair([1.0, -2.0, 3.0])

        db_optimizer = AdamW([
            {
                "params": [db_param],
                "lr": 0.001,
                "weight_decay": 0.0,
            }
        ])

        torch_optimizer = torch.optim.AdamW(
            [
                {
                    "params": [torch_param],
                    "lr": 0.001,
                    "weight_decay": 0.0,
                }
            ]
        )

        gradients = [
            [0.5, -0.3, 0.2],
            [0.2, 0.4, -0.1],
            [-0.3, 0.1, 0.5],
        ]

        for grad in gradients:
            set_grads(db_param, torch_param, grad)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_param, torch_param)


# ============================================================
# Parameter groups
# ============================================================

class TestParameterGroups:

    def test_adamw_different_weight_decay(self):
        db_p1, torch_p1 = make_parameter_pair([1.0, 2.0])
        db_p2, torch_p2 = make_parameter_pair([3.0, 4.0])

        db_optimizer = AdamW([
            {
                "params": [db_p1],
                "weight_decay": 0.1,
            },
            {
                "params": [db_p2],
                "weight_decay": 0.0,
            },
        ], lr=0.001)

        torch_optimizer = torch.optim.AdamW(
            [
                {
                    "params": [torch_p1],
                    "weight_decay": 0.1,
                },
                {
                    "params": [torch_p2],
                    "weight_decay": 0.0,
                },
            ],
            lr=0.001,
        )

        gradients = [
            ([0.5, -0.3], [0.2, 0.4]),
            ([0.2, 0.1], [-0.3, 0.5]),
            ([-0.1, 0.4], [0.3, -0.2]),
        ]

        for grad1, grad2 in gradients:
            set_grads(db_p1, torch_p1, grad1)
            set_grads(db_p2, torch_p2, grad2)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_p1, torch_p1)
            assert_parameters_close(db_p2, torch_p2)

    def test_adam_different_learning_rates(self):
        db_p1, torch_p1 = make_parameter_pair([1.0, 2.0])
        db_p2, torch_p2 = make_parameter_pair([3.0, 4.0])

        db_optimizer = Adam([
            {
                "params": [db_p1],
                "lr": 0.001,
            },
            {
                "params": [db_p2],
                "lr": 0.01,
            },
        ])

        torch_optimizer = torch.optim.Adam(
            [
                {
                    "params": [torch_p1],
                    "lr": 0.001,
                },
                {
                    "params": [torch_p2],
                    "lr": 0.01,
                },
            ]
        )

        gradients = [
            ([0.5, -0.3], [0.2, 0.4]),
            ([0.2, 0.1], [-0.3, 0.5]),
            ([-0.1, 0.4], [0.3, -0.2]),
        ]

        for grad1, grad2 in gradients:
            set_grads(db_p1, torch_p1, grad1)
            set_grads(db_p2, torch_p2, grad2)

            db_optimizer.step()
            torch_optimizer.step()

            assert_parameters_close(db_p1, torch_p1)
            assert_parameters_close(db_p2, torch_p2)


# ============================================================
# Common optimizer behavior
# ============================================================

class TestCommonOptimizerBehavior:

    @pytest.mark.parametrize(
        "optimizer_class, extra_kwargs",
        [
            (SGD, {"momentum": 0.9}),
            (Adam, {}),
            (AdamW, {}),
        ],
    )
    def test_none_gradient(self, optimizer_class, extra_kwargs):
        db_param, torch_param = make_parameter_pair([1.0, 2.0, 3.0])

        db_optimizer = optimizer_class([
            {
                "params": [db_param],
                "lr": 0.01,
                **extra_kwargs,
            }
        ])

        torch_optimizer_class = {
            SGD: torch.optim.SGD,
            Adam: torch.optim.Adam,
            AdamW: torch.optim.AdamW,
        }[optimizer_class]

        torch_optimizer = torch_optimizer_class(
            [
                {
                    "params": [torch_param],
                    "lr": 0.01,
                    **extra_kwargs,
                }
            ]
        )

        # Neither parameter has a gradient.
        db_optimizer.step()
        torch_optimizer.step()

        assert_parameters_close(db_param, torch_param)

    @pytest.mark.parametrize(
        "optimizer_class, extra_kwargs",
        [
            (SGD, {"momentum": 0.9}),
            (Adam, {}),
            (AdamW, {}),
        ],
    )
    def test_zero_learning_rate(self, optimizer_class, extra_kwargs):
        db_param, torch_param = make_parameter_pair([1.0, 2.0, 3.0])

        original = db_param.data.copy()

        db_optimizer = optimizer_class([
            {
                "params": [db_param],
                "lr": 0.0,
                **extra_kwargs,
            }
        ])

        torch_optimizer_class = {
            SGD: torch.optim.SGD,
            Adam: torch.optim.Adam,
            AdamW: torch.optim.AdamW,
        }[optimizer_class]

        torch_optimizer = torch_optimizer_class(
            [
                {
                    "params": [torch_param],
                    "lr": 0.0,
                    **extra_kwargs,
                }
            ]
        )

        grad = [0.5, -0.3, 0.2]
        set_grads(db_param, torch_param, grad)

        db_optimizer.step()
        torch_optimizer.step()

        np.testing.assert_array_equal(db_param.data, original)
        assert_parameters_close(db_param, torch_param)

    @pytest.mark.parametrize(
        "optimizer_class, extra_kwargs",
        [
            (SGD, {"momentum": 0.9}),
            (Adam, {}),
            (AdamW, {}),
        ],
    )
    def test_zero_grad_preserves_optimizer_state(
        self, optimizer_class, extra_kwargs
    ):
        db_param, torch_param = make_parameter_pair([1.0, 2.0, 3.0])

        db_optimizer = optimizer_class([
            {
                "params": [db_param],
                "lr": 0.01,
                **extra_kwargs,
            }
        ])

        grad = [0.5, -0.3, 0.2]
        set_grads(db_param, torch_param, grad)

        db_optimizer.step()

        # Snapshot the optimizer state after an update.
        state_before = snapshot_value(db_optimizer.state[id(db_param)])

        # Clearing gradients must not reset optimizer state.
        db_optimizer.zero_grad()

        assert db_param.grad is None

        state_after = snapshot_value(db_optimizer.state[id(db_param)])

        assert_state_equal(state_after, state_before)
