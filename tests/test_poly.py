import numpy as np
from hypothesis import given, settings, strategies as st

from mlwe import poly

Q = 97


@st.composite
def ring_elems(draw, count=1):
    n = draw(st.sampled_from([1, 2, 4, 8, 16]))
    polys = [
        np.array(draw(st.lists(st.integers(0, Q - 1), min_size=n, max_size=n)), dtype=np.int64)
        for _ in range(count)
    ]
    return polys


@settings(max_examples=150, deadline=None)
@given(ring_elems(count=3))
def test_mul_associative(ps):
    a, b, c = ps
    assert np.array_equal(poly.mul(poly.mul(a, b, Q), c, Q), poly.mul(a, poly.mul(b, c, Q), Q))


@settings(max_examples=150, deadline=None)
@given(ring_elems(count=2))
def test_mul_commutative(ps):
    a, b = ps
    assert np.array_equal(poly.mul(a, b, Q), poly.mul(b, a, Q))


@settings(max_examples=150, deadline=None)
@given(ring_elems(count=3))
def test_distributive(ps):
    a, b, c = ps
    lhs = poly.mul(a, poly.add(b, c, Q), Q)
    rhs = poly.add(poly.mul(a, b, Q), poly.mul(a, c, Q), Q)
    assert np.array_equal(lhs, rhs)


@settings(max_examples=50, deadline=None)
@given(st.sampled_from([1, 2, 4, 8, 16, 32]))
def test_x_to_the_n_is_minus_one(n):
    x = poly.x_power(1, n, Q)
    acc = poly.x_power(0, n, Q)  # 1
    for _ in range(n):
        acc = poly.mul(acc, x, Q)
    minus_one = poly.reduce(np.array([-1] + [0] * (n - 1)), Q)
    assert np.array_equal(acc, minus_one)
    assert np.array_equal(poly.x_power(n, n, Q), minus_one)


@settings(max_examples=100, deadline=None)
@given(ring_elems(count=1))
def test_one_is_identity(ps):
    (a,) = ps
    one = poly.x_power(0, len(a), Q)
    assert np.array_equal(poly.mul(a, one, Q), a)


def test_mul_matches_naive_polynomial_division():
    """Cross-check: full product with np.polymul, then reduce mod x^n+1 by hand."""
    rng = np.random.default_rng(0)
    for n in [2, 4, 8]:
        a, b = rng.integers(0, Q, n), rng.integers(0, Q, n)
        full = np.convolve(a, b)  # degree 2n-2, low-to-high
        red = full[:n].copy()
        red[: len(full) - n] -= full[n:]
        assert np.array_equal(poly.mul(a, b, Q), red % Q)


def test_cbd_range():
    rng = np.random.default_rng(1)
    for eta in [0, 1, 2, 3]:
        e = poly.sample_cbd(256, eta, Q, rng)
        assert poly.inf_norm(e, Q) <= eta


@settings(max_examples=100, deadline=None)
@given(ring_elems(count=2))
def test_fast_mul_matches_loop(ps):
    a, b = ps
    assert np.array_equal(poly.mul(a, b, Q), poly.mul_loop(a, b, Q))
