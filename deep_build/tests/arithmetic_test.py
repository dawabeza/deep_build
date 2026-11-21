"""
Test an autograd engine against PyTorch (the oracle).

Ops covered: + - * / % ** abs neg   (no broadcasting: operands share a shape)

Run:  pytest -v test_autograd_vs_torch.py

Only the ADAPTER section below needs editing to match your engine's API.
"""
import numpy as np
import pytest
import torch

# =====================================================================
# ADAPTER: edit these 4 lines/functions to match your engine
# =====================================================================
from deep_build.tensor import Tensor  # TODO: your module / class name


def make(arr):
    """numpy float64 array -> your tensor that tracks gradients."""
    return Tensor(arr.copy(), requires_grad=True)  # TODO: adjust constructor


def value(t):
    """your tensor -> numpy float64 array (forward result)."""
    return np.asarray(t.data, dtype=np.float64)


def grad(t):
    """your tensor -> numpy float64 array (accumulated .grad)."""
    return np.asarray(t.grad, dtype=np.float64)


def run_backward(out, seed):
    """Backprop from `out`, seeding d(loss)/d(out) = seed (numpy array).

    Works with either style:
      * backward(self, grad=None)  -> we pass the seed in
      * backward(self)             -> we set out.grad = seed first
        (NOTE: this fails if your backward() overwrites out.grad with ones;
         in that case give backward() an optional `grad` argument.)
    """
    import inspect
    if len(inspect.signature(out.backward).parameters) > 0:
        out.backward(seed.copy())
    else:
        out.grad = seed.copy()
        out.backward()


# =====================================================================
# Harness
# =====================================================================
RTOL, ATOL = 1e-7, 1e-9
SHAPES = [(), (1,), (5,), (3, 4), (2, 3, 4)]


def rng_for(name, shape):
    import zlib  # deterministic across runs (str hash() is randomized)
    return np.random.default_rng(zlib.crc32(repr((name, shape)).encode()))


def check(fn, arrays, seed_rng=None):
    """
    fn is written once using only operators, so it runs on both engines.
    Compares forward values and every input's gradient against torch.
    """
    # ours
    mine_in = [make(a) for a in arrays]
    mine_out = fn(*mine_in)

    # torch oracle (float64 so tolerances are tight)
    t_in = [torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in arrays]
    t_out = fn(*t_in)

    np.testing.assert_allclose(value(mine_out), t_out.detach().numpy(),
                               rtol=RTOL, atol=ATOL, err_msg="forward mismatch")

    r = seed_rng or np.random.default_rng(0)
    seed = r.uniform(0.5, 1.5, size=t_out.shape) * r.choice([-1, 1], size=t_out.shape)
    run_backward(mine_out, seed)
    t_out.backward(torch.tensor(seed, dtype=torch.float64))

    for i, (m, t) in enumerate(zip(mine_in, t_in)):
        np.testing.assert_allclose(grad(m), t.grad.numpy(),
                                   rtol=RTOL, atol=ATOL,
                                   err_msg=f"grad mismatch for input {i}")


# ---- input generators (keep away from singularities / kinks) ---------
def any_val(r, shape):
    return r.uniform(-3, 3, size=shape)


def nonzero(r, shape, lo=0.5, hi=3):
    """magnitude in [lo, hi], random sign: safe denominator / abs input."""
    return r.uniform(lo, hi, size=shape) * r.choice([-1.0, 1.0], size=shape)


def positive(r, shape, lo=0.2, hi=3):
    return r.uniform(lo, hi, size=shape)


def mod_pair(r, shape):
    """a, b with a/b safely away from an integer (floor() discontinuity)."""
    a, b = any_val(r, shape) * 2, nonzero(r, shape, 0.7, 3)
    for _ in range(100):
        frac = np.abs(a / b - np.round(a / b))
        bad = frac < 1e-2
        if not np.any(bad):
            break
        a = np.where(bad, any_val(r, shape) * 2, a)
    return a, b


# =====================================================================
# Binary tensor-tensor ops
# =====================================================================
@pytest.mark.parametrize("shape", SHAPES)
def test_add(shape):
    r = rng_for("add", shape)
    check(lambda a, b: a + b, [any_val(r, shape), any_val(r, shape)], r)


@pytest.mark.parametrize("shape", SHAPES)
def test_sub(shape):
    r = rng_for("sub", shape)
    check(lambda a, b: a - b, [any_val(r, shape), any_val(r, shape)], r)


@pytest.mark.parametrize("shape", SHAPES)
def test_mul(shape):
    r = rng_for("mul", shape)
    check(lambda a, b: a * b, [any_val(r, shape), any_val(r, shape)], r)


@pytest.mark.parametrize("shape", SHAPES)
def test_div(shape):
    r = rng_for("div", shape)
    check(lambda a, b: a / b, [any_val(r, shape), nonzero(r, shape)], r)


@pytest.mark.parametrize("shape", SHAPES)
def test_mod(shape):
    # Python/torch.remainder semantics: result takes the sign of the divisor.
    # d/da = 1, d/db = -floor(a / b)
    r = rng_for("mod", shape)
    a, b = mod_pair(r, shape)
    check(lambda x, y: x % y, [a, b], r)


@pytest.mark.parametrize("shape", SHAPES)
def test_pow_tensor_tensor(shape):
    # base must be > 0 so d/d(exponent) = x**y * log(x) is defined
    r = rng_for("pow_tt", shape)
    check(lambda a, b: a ** b, [positive(r, shape), r.uniform(-2, 2, size=shape)], r)


# =====================================================================
# Unary ops
# =====================================================================
@pytest.mark.parametrize("shape", SHAPES)
def test_neg(shape):
    r = rng_for("neg", shape)
    check(lambda a: -a, [any_val(r, shape)], r)


@pytest.mark.parametrize("shape", SHAPES)
def test_abs(shape):
    r = rng_for("abs", shape)
    check(lambda a: abs(a), [nonzero(r, shape)], r)


def test_abs_at_zero_subgradient():
    # torch defines d|x|/dx at 0 as 0 (sign(0)).
    check(lambda a: abs(a), [np.array([0.0, -2.0, 3.0, 0.0])])


# =====================================================================
# Python scalar operands (needs __radd__, __rsub__, ... on your class)
# =====================================================================
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("name,fn,gen", [
    ("add_s",   lambda a: a + 2.5,   any_val),
    ("radd_s",  lambda a: 2.5 + a,   any_val),
    ("sub_s",   lambda a: a - 2.5,   any_val),
    ("rsub_s",  lambda a: 2.5 - a,   any_val),
    ("mul_s",   lambda a: a * -1.5,  any_val),
    ("rmul_s",  lambda a: -1.5 * a,  any_val),
    ("div_s",   lambda a: a / 4.0,   any_val),
    ("rdiv_s",  lambda a: 4.0 / a,   nonzero),
    ("mod_s",   lambda a: a % 1.3,   any_val),
    ("rmod_s",  lambda a: 7.3 % a,   lambda r, s: nonzero(r, s, 1.1, 3)),
    ("pow_int", lambda a: a ** 3,    any_val),        # negative base OK
    ("pow_sq",  lambda a: a ** 2,    any_val),
    ("pow_flt", lambda a: a ** 0.5,  positive),
    ("pow_neg", lambda a: a ** -2,   nonzero),
    ("pow_0",   lambda a: a ** 0,    any_val),        # grad must be 0
    ("rpow_s",  lambda a: 2.0 ** a,  any_val),
])
def test_scalar_operand(name, fn, gen, shape):
    r = rng_for(name, shape)
    a = gen(r, shape)
    if name == "mod_s":  # keep away from floor() jumps
        for _ in range(100):
            bad = np.abs(a / 1.3 - np.round(a / 1.3)) < 1e-2
            if not bad.any():
                break
            a = np.where(bad, any_val(r, shape), a)
    if name == "rmod_s":
        for _ in range(100):
            bad = np.abs(7.3 / a - np.round(7.3 / a)) < 1e-2
            if not bad.any():
                break
            a = np.where(bad, nonzero(r, shape, 1.1, 3), a)
    check(fn, [a], r)


# =====================================================================
# Graph structure: reuse, chaining, accumulation
# =====================================================================
@pytest.mark.parametrize("shape", [(), (5,), (3, 4)])
def test_same_input_used_twice(shape):
    r = rng_for("reuse", shape)
    check(lambda a: a * a + a - a / (a * a + 1.0), [any_val(r, shape)], r)


@pytest.mark.parametrize("shape", [(), (5,), (3, 4)])
def test_diamond_graph(shape):
    r = rng_for("diamond", shape)

    def f(a, b):
        c = a * b
        d = a + b
        return c / (abs(d) + 1.0) - (-c) ** 2

    check(f, [any_val(r, shape), any_val(r, shape)], r)


@pytest.mark.parametrize("shape", [(), (5,), (3, 4)])
def test_long_chain_all_ops(shape):
    r = rng_for("chain", shape)

    def f(a, b, c):
        x = (a + b) * c - a / (abs(c) + 0.5)
        y = -(x ** 2) + abs(b)
        z = (abs(y) + 1.0) ** 0.5 + (b * b + 1.0) ** a
        return z - y / (c * c + 1.0)

    check(f, [any_val(r, shape) * 0.5, any_val(r, shape) * 0.5,
              nonzero(r, shape)], r)


def test_mod_in_a_graph():
    r = np.random.default_rng(1)
    a, b = mod_pair(r, (6,))
    check(lambda x, y: (x % y) * x + (x - y) % (abs(y) + 0.37 * 0 + 5.0) * 0 + (x % y) ** 2,
          [a, b], r)


def test_independent_leaves_dont_mix():
    # gradients of unused-in-this-branch inputs should still match (zeros/None
    # semantics differ between engines, so we only test used inputs here)
    r = np.random.default_rng(2)
    check(lambda a, b, c: a * b + c, [any_val(r, (4,)) for _ in range(3)], r)