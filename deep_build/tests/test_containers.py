import numpy as np
import pytest
import torch
import torch.nn as nn

from deep_build.tensor import Tensor
from deep_build.nn import (
    Module,
    Linear,
    ModuleList,
    ModuleDict,
    Sequential,
)


# ============================================================
# Helpers
# ============================================================

def assert_close(actual, expected, atol=1e-6, rtol=1e-5):
    if isinstance(actual, Tensor):
        actual = actual.numpy()
    
    if isinstance(expected, Tensor):
        expected = expected.numpy()

    if isinstance(expected, torch.Tensor):
        expected = expected.detach().numpy()

    np.testing.assert_allclose(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    )


def copy_linear_weights(deep_modules, torch_modules):
    """Copy corresponding Linear weights from deep_build to PyTorch."""
    for deep_layer, torch_layer in zip(deep_modules, torch_modules):
        if isinstance(deep_layer, Linear):
            torch_layer.weight.data.copy_(
                torch.tensor(
                    deep_layer.weight.numpy(),
                    dtype=torch.float64,
                )
            )

            if deep_layer.bias is not None:
                torch_layer.bias.data.copy_(
                    torch.tensor(
                        deep_layer.bias.numpy(),
                        dtype=torch.float64,
                    )
                )


# ============================================================
# Activation wrappers
# ============================================================

# Your activations are Tensor methods. These wrappers allow
# them to be used as modules inside Sequential.

class ReLU(Module):
    def forward(self, x):
        return x.relu()


class GELU(Module):
    def forward(self, x):
        return x.gelu()


class LeakyReLU(Module):
    def __init__(self, negative_slope=0.01):
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x):
        return x.lrelu(self.negative_slope)


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


# ============================================================
# Test models
# ============================================================

class ModuleListModel(Module):
    def __init__(self):
        super().__init__()

        self.layers = ModuleList([
            Linear(8, 16),
            Linear(16, 12),
            Linear(12, 4),
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TorchModuleListModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.ModuleList([
            nn.Linear(8, 16),
            nn.Linear(16, 12),
            nn.Linear(12, 4),
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class SequentialModel(Module):
    def __init__(self):
        super().__init__()

        self.layers = Sequential([
            Linear(8, 16),
            ReLU(),
            Linear(16, 16),
            GELU(),
            Linear(16, 12),
            LeakyReLU(0.01),
            Linear(12, 4),
            Tanh(),
        ])

    def forward(self, x):
        return self.layers(x)


class TorchSequentialModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.GELU(approximate="tanh"),
            nn.Linear(16, 12),
            nn.LeakyReLU(0.01),
            nn.Linear(12, 4),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.layers(x)


class ModuleDictModel(Module):
    def __init__(self):
        super().__init__()

        self.layers = ModuleDict({
            "encoder": Linear(8, 16),
            "hidden": Linear(16, 12),
            "decoder": Linear(12, 4),
        })

    def forward(self, x):
        x = self.layers["encoder"](x)
        x = x.relu()
        x = self.layers["hidden"](x)
        x = x.gelu()
        x = self.layers["decoder"](x)
        return x


class TorchModuleDictModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.layers = nn.ModuleDict({
            "encoder": nn.Linear(8, 16),
            "hidden": nn.Linear(16, 12),
            "decoder": nn.Linear(12, 4),
        })

    def forward(self, x):
        x = self.layers["encoder"](x)
        x = torch.relu(x)
        x = self.layers["hidden"](x)
        x = torch.nn.functional.gelu(x, approximate="tanh")
        x = self.layers["decoder"](x)
        return x


# ============================================================
# 1. ModuleList: construction
# ============================================================

def test_modulelist_empty_construction():
    layers = ModuleList()

    assert len(layers) == 0
    assert list(layers) == []


def test_modulelist_construction():
    modules = [
        Linear(4, 8),
        Linear(8, 16),
        Linear(16, 2),
    ]

    layers = ModuleList(modules)

    assert len(layers) == 3

    for i, module in enumerate(modules):
        assert layers[i] is module
        assert layers._modules[str(i)] is module


def test_modulelist_preserves_order():
    modules = [Linear(4, 4) for _ in range(5)]
    layers = ModuleList(modules)

    assert list(layers) == modules
    assert list(layers._modules.keys()) == [
        "0", "1", "2", "3", "4"
    ]


# ============================================================
# 2. ModuleList: append and extend
# ============================================================

def test_modulelist_append():
    layers = ModuleList()

    first = Linear(4, 8)
    second = Linear(8, 2)

    layers.append(first)
    layers.append(second)

    assert len(layers) == 2
    assert layers[0] is first
    assert layers[1] is second

    assert layers._modules["0"] is first
    assert layers._modules["1"] is second


def test_modulelist_extend():
    layers = ModuleList()

    modules = [
        Linear(4, 8),
        Linear(8, 16),
        Linear(16, 2),
    ]

    layers.extend(modules)

    assert len(layers) == 3
    assert list(layers) == modules


def test_modulelist_extend_after_append():
    layers = ModuleList()

    first = Linear(4, 8)
    second = Linear(8, 16)
    third = Linear(16, 2)

    layers.append(first)
    layers.extend([second, third])

    assert list(layers) == [first, second, third]


def test_modulelist_rejects_non_modules():
    layers = ModuleList()

    with pytest.raises((TypeError, ValueError)):
        layers.append("not a module")

    with pytest.raises((TypeError, ValueError)):
        layers.extend([Linear(4, 8), "not a module"])


# ============================================================
# 3. ModuleList: indexing and assignment
# ============================================================

def test_modulelist_getitem():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
        Linear(16, 2),
    ])

    assert layers[0] is layers._modules["0"]
    assert layers[1] is layers._modules["1"]
    assert layers[-1] is layers._modules["2"]


def test_modulelist_setitem():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
    ])

    replacement = Linear(4, 12)
    layers[0] = replacement

    assert layers[0] is replacement
    assert layers._modules["0"] is replacement
    assert len(layers) == 2


def test_modulelist_setitem_rejects_non_module():
    layers = ModuleList([Linear(4, 8)])

    with pytest.raises((TypeError, ValueError)):
        layers[0] = "not a module"


def test_modulelist_negative_indexing():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
        Linear(16, 2),
    ])

    assert layers[-1] is layers[2]
    assert layers[-2] is layers[1]
    assert layers[-3] is layers[0]


def test_modulelist_out_of_range():
    layers = ModuleList([Linear(4, 8)])

    with pytest.raises(IndexError):
        _ = layers[1]

    with pytest.raises(IndexError):
        _ = layers[-2]


# ============================================================
# 4. ModuleList: iteration and containment
# ============================================================

def test_modulelist_iteration():
    modules = [
        Linear(4, 8),
        Linear(8, 16),
        Linear(16, 2),
    ]

    layers = ModuleList(modules)

    assert list(iter(layers)) == modules


def test_modulelist_contains():
    first = Linear(4, 8)
    second = Linear(8, 16)

    layers = ModuleList([first])

    assert first in layers
    assert second not in layers


def test_modulelist_iteration_after_replacement():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
    ])

    replacement = Linear(4, 12)
    layers[0] = replacement

    assert list(layers)[0] is replacement


# ============================================================
# 5. ModuleList: registration and parameters
# ============================================================

def test_modulelist_parameters():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
        Linear(16, 2),
    ])

    parameters = list(layers.parameters())

    assert len(parameters) == 6


def test_modulelist_parameter_shapes():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
    ])

    shapes = [p.numpy().shape for p in layers.parameters()]

    assert shapes == [
        (8, 4), (8,),
        (16, 8), (16,),
    ]


def test_modulelist_nested_registration():
    outer = ModuleList([
        ModuleList([
            Linear(4, 8),
            Linear(8, 4),
        ]),
        Linear(4, 2),
    ])

    assert len(list(outer.parameters())) == 6

    assert outer[0][0] is outer._modules["0"]._modules["0"]
    assert outer[0][1] is outer._modules["0"]._modules["1"]


def test_modulelist_model_registration():
    model = ModuleListModel()

    model_parameters = list(model.parameters())
    list_parameters = list(model.layers.parameters())

    assert len(model_parameters) == len(list_parameters)

    for p1, p2 in zip(model_parameters, list_parameters):
        assert p1 is p2


# ============================================================
# 6. ModuleList: train and eval
# ============================================================

def test_modulelist_train_propagation():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
    ])

    layers.eval()
    layers.train()

    for layer in layers:
        assert layer.training is True


def test_modulelist_eval_propagation():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 16),
    ])

    layers.eval()

    for layer in layers:
        assert layer.training is False


def test_nested_modulelist_train_eval():
    layers = ModuleList([
        ModuleList([
            Linear(4, 8),
            Linear(8, 4),
        ]),
        Linear(4, 2),
    ])

    layers.eval()

    for module in layers:
        assert module.training is False

        if isinstance(module, ModuleList):
            for child in module:
                assert child.training is False

    layers.train()

    for module in layers:
        assert module.training is True

        if isinstance(module, ModuleList):
            for child in module:
                assert child.training is True


# ============================================================
# 7. ModuleList: state_dict
# ============================================================

def test_modulelist_state_dict_keys():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 2),
    ])

    state = layers.state_dict()

    assert set(state.keys()) == {
        "0.weight",
        "0.bias",
        "1.weight",
        "1.bias",
    }


def test_modulelist_state_dict_values():
    layers = ModuleList([
        Linear(4, 8),
        Linear(8, 2),
    ])

    state = layers.state_dict()

    assert_close(state["0.weight"], layers[0].weight.numpy())
    assert_close(state["0.bias"], layers[0].bias.numpy())
    assert_close(state["1.weight"], layers[1].weight.numpy())
    assert_close(state["1.bias"], layers[1].bias.numpy())


# ============================================================
# 8. ModuleList: forward and backward oracle
# ============================================================

def test_modulelist_forward_matches_torch():
    np.random.seed(42)
    torch.manual_seed(42)

    model = ModuleListModel()
    torch_model = TorchModuleListModel().double()

    copy_linear_weights(model.layers, torch_model.layers)

    x = np.random.randn(5, 8)

    actual = model(Tensor(x))
    expected = torch_model(torch.tensor(x, dtype=torch.float64))

    assert_close(actual, expected)


def test_modulelist_backward_matches_torch():
    np.random.seed(123)
    torch.manual_seed(123)

    model = ModuleListModel()
    torch_model = TorchModuleListModel().double()

    copy_linear_weights(model.layers, torch_model.layers)

    x = np.random.randn(5, 8)

    deep_x = Tensor(x, requires_grad=True)
    torch_x = torch.tensor(
        x, dtype=torch.float64, requires_grad=True
    )

    deep_output = model(deep_x)
    torch_output = torch_model(torch_x)

    deep_loss = (deep_output ** 2).mean()
    torch_loss = (torch_output ** 2).mean()

    deep_loss.backward()
    torch_loss.backward()

    assert_close(deep_loss, torch_loss)
    assert_close(deep_x.grad, torch_x.grad)

    for deep_layer, torch_layer in zip(
        model.layers, torch_model.layers
    ):
        assert_close(deep_layer.weight.grad, torch_layer.weight.grad)
        assert_close(deep_layer.bias.grad, torch_layer.bias.grad)


# ============================================================
# 9. ModuleList: large stress tests
# ============================================================

def test_modulelist_large_number_of_modules():
    count = 100

    layers = ModuleList([
        Linear(4, 4) for _ in range(count)
    ])

    assert len(layers) == count
    assert len(list(layers)) == count
    assert len(list(layers.parameters())) == count * 2

    for i in range(count):
        assert layers[i] is layers._modules[str(i)]


def test_modulelist_repeated_append_extend():
    layers = ModuleList()

    for _ in range(20):
        layers.append(Linear(4, 4))
        layers.extend([
            Linear(4, 4),
            Linear(4, 4),
        ])

    assert len(layers) == 60
    assert len(list(layers.parameters())) == 120

    assert list(layers._modules.keys()) == [
        str(i) for i in range(60)
    ]


# ============================================================
# 10. Sequential: construction
# ============================================================

def test_sequential_empty_construction():
    layers = Sequential()

    assert len(layers) == 0
    assert list(layers) == []


def test_sequential_construction():
    modules = [
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ]

    layers = Sequential(modules)

    assert len(layers) == 3
    assert list(layers) == modules

    for i, module in enumerate(modules):
        assert layers[i] is module
        assert layers._modules[str(i)] is module


def test_sequential_preserves_order():
    modules = [
        Linear(4, 4),
        ReLU(),
        Linear(4, 4),
        Tanh(),
    ]

    layers = Sequential(modules)

    assert list(layers) == modules
    assert list(layers._modules.keys()) == [
        "0", "1", "2", "3"
    ]


# ============================================================
# 11. Sequential: append and extend
# ============================================================

def test_sequential_append():
    layers = Sequential()

    first = Linear(4, 8)
    second = ReLU()

    layers.append(first)
    layers.append(second)

    assert len(layers) == 2
    assert layers[0] is first
    assert layers[1] is second


def test_sequential_extend():
    layers = Sequential()

    modules = [
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ]

    layers.extend(modules)

    assert len(layers) == 3
    assert list(layers) == modules


def test_sequential_extend_after_append():
    layers = Sequential()

    first = Linear(4, 8)
    second = ReLU()
    third = Linear(8, 2)

    layers.append(first)
    layers.extend([second, third])

    assert list(layers) == [first, second, third]


def test_sequential_rejects_non_modules():
    layers = Sequential()

    with pytest.raises((TypeError, ValueError)):
        layers.append("not a module")

    with pytest.raises((TypeError, ValueError)):
        layers.extend([Linear(4, 8), "not a module"])


# ============================================================
# 12. Sequential: indexing, assignment, iteration
# ============================================================

def test_sequential_getitem():
    layers = Sequential([
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ])

    assert layers[0] is layers._modules["0"]
    assert layers[1] is layers._modules["1"]
    assert layers[-1] is layers._modules["2"]


def test_sequential_setitem():
    layers = Sequential([
        Linear(4, 8),
        ReLU(),
    ])

    replacement = Tanh()
    layers[1] = replacement

    assert layers[1] is replacement
    assert layers._modules["1"] is replacement


def test_sequential_setitem_rejects_non_module():
    layers = Sequential([Linear(4, 8)])

    with pytest.raises((TypeError, ValueError)):
        layers[0] = "not a module"


def test_sequential_negative_indexing():
    layers = Sequential([
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ])

    assert layers[-1] is layers[2]
    assert layers[-2] is layers[1]


def test_sequential_iteration():
    modules = [
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ]

    layers = Sequential(modules)

    assert list(layers) == modules


def test_sequential_contains():
    first = Linear(4, 8)
    second = ReLU()

    layers = Sequential([first])

    assert first in layers
    assert second not in layers


# ============================================================
# 13. Sequential: automatic forward pass
# ============================================================

def test_sequential_forward_single_module():
    layer = Linear(4, 8)
    sequential = Sequential([layer])

    x = Tensor(np.random.randn(3, 4))

    actual = sequential(x)
    expected = layer(x)

    assert_close(actual, expected)


def test_sequential_forward_multiple_modules():
    sequential = Sequential([
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ])

    x = Tensor(np.random.randn(5, 4))

    actual = sequential(x)

    expected = sequential[2](
        sequential[1](
            sequential[0](x)
        )
    )

    assert_close(actual, expected)


def test_sequential_forward_matches_torch():
    np.random.seed(42)
    torch.manual_seed(42)

    model = SequentialModel()
    torch_model = TorchSequentialModel().double()

    copy_linear_weights(model.layers, torch_model.layers)

    x = np.random.randn(10, 8)

    actual = model(Tensor(x))
    expected = torch_model(torch.tensor(x, dtype=torch.float64))

    assert_close(actual, expected, atol=1e-6, rtol=1e-5)


def test_sequential_backward_matches_torch():
    np.random.seed(123)
    torch.manual_seed(123)

    model = SequentialModel()
    torch_model = TorchSequentialModel().double()

    copy_linear_weights(model.layers, torch_model.layers)

    x = np.random.randn(10, 8)

    deep_x = Tensor(x, requires_grad=True)
    torch_x = torch.tensor(
        x, dtype=torch.float64, requires_grad=True
    )

    deep_output = model(deep_x)
    torch_output = torch_model(torch_x)

    deep_loss = (deep_output ** 2).mean()
    torch_loss = (torch_output ** 2).mean()

    deep_loss.backward()
    torch_loss.backward()

    assert_close(deep_loss, torch_loss)
    assert_close(deep_x.grad, torch_x.grad)

    for deep_layer, torch_layer in zip(
        model.layers, torch_model.layers
    ):
        if isinstance(deep_layer, Linear):
            assert_close(
                deep_layer.weight.grad,
                torch_layer.weight.grad,
            )
            assert_close(
                deep_layer.bias.grad,
                torch_layer.bias.grad,
            )


# ============================================================
# 14. Sequential: parameters, train/eval, state_dict
# ============================================================

def test_sequential_parameters():
    layers = Sequential([
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ])

    assert len(list(layers.parameters())) == 4


def test_sequential_train_eval():
    layers = Sequential([
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
        Tanh(),
    ])

    layers.eval()

    for layer in layers:
        assert layer.training is False

    layers.train()

    for layer in layers:
        assert layer.training is True


def test_sequential_state_dict_keys():
    layers = Sequential([
        Linear(4, 8),
        ReLU(),
        Linear(8, 2),
    ])

    assert set(layers.state_dict().keys()) == {
        "0.weight",
        "0.bias",
        "2.weight",
        "2.bias",
    }


def test_sequential_nested_registration():
    layers = Sequential([
        Linear(4, 8),
        Sequential([
            Linear(8, 8),
            ReLU(),
        ]),
        Linear(8, 2),
    ])

    assert len(list(layers.parameters())) == 6

    assert layers[1][0] is layers._modules["1"]._modules["0"]


# ============================================================
# 15. ModuleDict: construction
# ============================================================

def test_moduledict_empty_construction():
    layers = ModuleDict()

    assert len(layers) == 0
    assert list(layers) == []


def test_moduledict_construction():
    modules = {
        "encoder": Linear(8, 16),
        "hidden": Linear(16, 12),
        "decoder": Linear(12, 4),
    }

    layers = ModuleDict(modules)

    assert len(layers) == 3

    for name, module in modules.items():
        assert layers[name] is module
        assert layers._modules[name] is module


def test_moduledict_preserves_insertion_order():
    layers = ModuleDict({
        "first": Linear(4, 8),
        "second": Linear(8, 16),
        "third": Linear(16, 2),
    })

    assert list(layers) == [
        "first", "second", "third"
    ]

    assert list(layers.keys()) == [
        "first", "second", "third"
    ]


# ============================================================
# 16. ModuleDict: keys, values, items
# ============================================================

def test_moduledict_keys():
    layers = ModuleDict({
        "encoder": Linear(8, 16),
        "decoder": Linear(16, 4),
    })

    assert list(layers.keys()) == ["encoder", "decoder"]


def test_moduledict_values():
    first = Linear(8, 16)
    second = Linear(16, 4)

    layers = ModuleDict({
        "encoder": first,
        "decoder": second,
    })

    assert list(layers.values()) == [first, second]


def test_moduledict_items():
    first = Linear(8, 16)
    second = Linear(16, 4)

    layers = ModuleDict({
        "encoder": first,
        "decoder": second,
    })

    assert list(layers.items()) == [
        ("encoder", first),
        ("decoder", second),
    ]


def test_moduledict_iteration():
    layers = ModuleDict({
        "encoder": Linear(8, 16),
        "decoder": Linear(16, 4),
    })

    assert list(iter(layers)) == ["encoder", "decoder"]


def test_moduledict_contains():
    layers = ModuleDict({
        "encoder": Linear(8, 16),
    })

    assert "encoder" in layers
    assert "decoder" not in layers


# ============================================================
# 17. ModuleDict: indexing and assignment
# ============================================================

def test_moduledict_getitem():
    encoder = Linear(8, 16)

    layers = ModuleDict({
        "encoder": encoder,
    })

    assert layers["encoder"] is encoder


def test_moduledict_setitem_new_key():
    layers = ModuleDict()

    encoder = Linear(8, 16)
    layers["encoder"] = encoder

    assert layers["encoder"] is encoder
    assert layers._modules["encoder"] is encoder
    assert len(layers) == 1


def test_moduledict_setitem_existing_key():
    layers = ModuleDict({
        "encoder": Linear(8, 16),
    })

    replacement = Linear(8, 32)
    layers["encoder"] = replacement

    assert layers["encoder"] is replacement
    assert layers._modules["encoder"] is replacement
    assert len(layers) == 1


def test_moduledict_setitem_preserves_order():
    layers = ModuleDict({
        "first": Linear(4, 4),
        "second": Linear(4, 4),
        "third": Linear(4, 4),
    })

    layers["second"] = Linear(4, 8)

    assert list(layers.keys()) == [
        "first", "second", "third"
    ]


def test_moduledict_setitem_rejects_non_module():
    layers = ModuleDict()

    with pytest.raises((TypeError, ValueError)):
        layers["invalid"] = "not a module"


def test_moduledict_getitem_missing_key():
    layers = ModuleDict()

    with pytest.raises(KeyError):
        _ = layers["missing"]


# ============================================================
# 18. ModuleDict: deletion
# ============================================================

def test_moduledict_delitem():
    layers = ModuleDict({
        "encoder": Linear(8, 16),
        "hidden": Linear(16, 12),
        "decoder": Linear(12, 4),
    })

    del layers["hidden"]

    assert len(layers) == 2
    assert "hidden" not in layers
    assert list(layers.keys()) == ["encoder", "decoder"]

    assert "hidden" not in layers._modules


def test_moduledict_delitem_missing_key():
    layers = ModuleDict()

    with pytest.raises(KeyError):
        del layers["missing"]


def test_moduledict_registration_after_deletion():
    layers = ModuleDict({
        "first": Linear(4, 4),
        "second": Linear(4, 4),
    })

    del layers["first"]

    third = Linear(4, 8)
    layers["third"] = third

    assert list(layers.keys()) == ["second", "third"]
    assert layers["third"] is third


# ============================================================
# 19. ModuleDict: parameters and registration
# ============================================================

def test_moduledict_parameters():
    layers = ModuleDict({
        "encoder": Linear(8, 16),
        "hidden": Linear(16, 12),
        "decoder": Linear(12, 4),
    })

    assert len(list(layers.parameters())) == 6


def test_moduledict_parameter_shapes():
    layers = ModuleDict({
        "encoder": Linear(4, 8),
        "decoder": Linear(8, 2),
    })

    shapes = [p.numpy().shape for p in layers.parameters()]

    assert shapes == [
        (8, 4), (8,),
        (2, 8), (2,),
    ]


def test_moduledict_nested_registration():
    layers = ModuleDict({
        "encoder": ModuleDict({
            "first": Linear(4, 8),
            "second": Linear(8, 4),
        }),
        "decoder": Linear(4, 2),
    })

    assert len(list(layers.parameters())) == 6

    assert (
        layers["encoder"]["first"]
        is layers._modules["encoder"]._modules["first"]
    )


def test_moduledict_replacement_updates_parameters():
    layers = ModuleDict({
        "encoder": Linear(4, 8),
    })

    old_parameters = list(layers.parameters())

    replacement = Linear(4, 16)
    layers["encoder"] = replacement

    new_parameters = list(layers.parameters())

    assert len(old_parameters) == 2
    assert len(new_parameters) == 2

    assert all(
        old is not new
        for old, new in zip(old_parameters, new_parameters)
    )


def test_moduledict_deletion_updates_parameters():
    layers = ModuleDict({
        "encoder": Linear(4, 8),
        "decoder": Linear(8, 2),
    })

    assert len(list(layers.parameters())) == 4

    del layers["encoder"]

    assert len(list(layers.parameters())) == 2


# ============================================================
# 20. ModuleDict: train/eval and state_dict
# ============================================================

def test_moduledict_train_eval():
    layers = ModuleDict({
        "encoder": Linear(4, 8),
        "activation": ReLU(),
        "decoder": Linear(8, 2),
    })

    layers.eval()

    for layer in layers.values():
        assert layer.training is False

    layers.train()

    for layer in layers.values():
        assert layer.training is True


def test_moduledict_state_dict_keys():
    layers = ModuleDict({
        "encoder": Linear(4, 8),
        "activation": ReLU(),
        "decoder": Linear(8, 2),
    })

    assert set(layers.state_dict().keys()) == {
        "encoder.weight",
        "encoder.bias",
        "decoder.weight",
        "decoder.bias",
    }


def test_moduledict_state_dict_values():
    layers = ModuleDict({
        "encoder": Linear(4, 8),
        "decoder": Linear(8, 2),
    })

    state = layers.state_dict()

    assert_close(
        state["encoder.weight"],
        layers["encoder"].weight.numpy(),
    )

    assert_close(
        state["decoder.bias"],
        layers["decoder"].bias.numpy(),
    )


# ============================================================
# 21. ModuleDict: forward and backward oracle
# ============================================================

def test_moduledict_model_registration():
    model = ModuleDictModel()

    assert len(list(model.parameters())) == 6
    assert len(list(model.layers.parameters())) == 6

    for p1, p2 in zip(
        model.parameters(),
        model.layers.parameters(),
    ):
        assert p1 is p2


def test_moduledict_forward_matches_torch():
    np.random.seed(42)
    torch.manual_seed(42)

    model = ModuleDictModel()
    torch_model = TorchModuleDictModel().double()

    for name in model.layers:
        copy_linear_weights(
            [model.layers[name]],
            [torch_model.layers[name]],
        )

    x = np.random.randn(10, 8)

    actual = model(Tensor(x))

    expected = torch_model(
        torch.tensor(x, dtype=torch.float64)
    )

    assert_close(actual, expected)


def test_moduledict_backward_matches_torch():
    np.random.seed(123)
    torch.manual_seed(123)

    model = ModuleDictModel()
    torch_model = TorchModuleDictModel().double()

    for name in model.layers:
        copy_linear_weights(
            [model.layers[name]],
            [torch_model.layers[name]],
        )

    x = np.random.randn(10, 8)

    deep_x = Tensor(x, requires_grad=True)
    torch_x = torch.tensor(
        x, dtype=torch.float64, requires_grad=True
    )

    deep_output = model(deep_x)
    torch_output = torch_model(torch_x)

    deep_loss = (deep_output ** 2).mean()
    torch_loss = (torch_output ** 2).mean()

    deep_loss.backward()
    torch_loss.backward()

    assert_close(deep_loss, torch_loss)
    assert_close(deep_x.grad, torch_x.grad)

    for name in ("encoder", "hidden", "decoder"):
        deep_layer = model.layers[name]
        torch_layer = torch_model.layers[name]

        assert_close(deep_layer.weight.grad, torch_layer.weight.grad)
        assert_close(deep_layer.bias.grad, torch_layer.bias.grad)


# ============================================================
# 22. Cross-container integration
# ============================================================

def test_modulelist_inside_sequential():
    model = Sequential([
        Linear(4, 8),
        Sequential([
            ReLU(),
            Linear(8, 8),
        ]),
        Tanh(),
    ])

    assert len(list(model.parameters())) == 4

    x = Tensor(np.random.randn(5, 4))
    output = model(x)

    assert output.numpy().shape == (5, 8)


def test_moduledict_inside_sequential():
    model = Sequential([
        Linear(4, 8),
        ModuleDict({
            "activation": ReLU(),
            "projection": Linear(8, 8),
        }),
        Tanh(),
    ])

    # ModuleDict itself does not implement forward.
    # Sequential should not be expected to call it automatically.
    assert len(list(model.parameters())) == 4


def test_all_containers_nested_registration():
    model = Module(
    )

    model.features = Sequential([
        Linear(4, 8),
        ModuleList([
            ReLU(),
            Linear(8, 8),
        ]),
    ])

    model.head = ModuleDict({
        "projection": Linear(8, 2),
    })

    assert len(list(model.parameters())) == 6

    model.eval()

    assert model.features.training is False
    assert model.features[0].training is False
    assert model.features[1].training is False
    assert model.features[1][0].training is False
    assert model.head.training is False
    assert model.head["projection"].training is False

    model.train()

    assert model.features.training is True
    assert model.head.training is True
    assert model.head["projection"].training is True
