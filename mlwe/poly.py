"""Arithmetic in the ring R_q = Z_q[x] / (x^n + 1).

A polynomial a(x) = a_0 + a_1 x + ... + a_{n-1} x^{n-1} is stored as a numpy
int64 array `a` of length n, with a[i] = a_i in [0, q).

Why x^n + 1?  In R_q we declare x^n = -1.  So when a product produces a term
c * x^(n+j), we rewrite it as c * x^n * x^j = -c * x^j: it "wraps around"
with a minus sign.  This is called *negacyclic* convolution.  (With x^n - 1
the wrap would have a plus sign: ordinary cyclic convolution.)

TOY CODE: not constant-time, not secure, for learning only.
"""
from __future__ import annotations

import numpy as np

Poly = np.ndarray


def reduce(a: Poly, q: int) -> Poly:
    """Reduce coefficients into [0, q)."""
    return np.mod(np.asarray(a, dtype=np.int64), q)


def centered(a: Poly, q: int) -> Poly:
    """Centered representative in (-q/2, q/2].  Small noise like q-1 becomes -1."""
    a = reduce(a, q)
    return np.where(a > q // 2, a - q, a)


def add(a: Poly, b: Poly, q: int) -> Poly:
    return reduce(a + b, q)


def sub(a: Poly, b: Poly, q: int) -> Poly:
    return reduce(a - b, q)


def mul(a: Poly, b: Poly, q: int) -> Poly:
    """Negacyclic schoolbook multiplication: O(n^2) (via np.convolve).

    For every pair (i, j) the term a_i * b_j lands on x^(i+j).
      * if i + j <  n: add to coefficient i+j
      * if i + j >= n: x^(i+j) = x^n * x^(i+j-n) = -x^(i+j-n), so SUBTRACT
        from coefficient i+j-n.
    """
    a = np.asarray(a, dtype=np.int64) % q
    b = np.asarray(b, dtype=np.int64) % q
    n = len(a)
    assert len(b) == n
    # full[t] = sum_{i+j=t} a_i b_j   for t = 0 .. 2n-2   (ordinary product)
    full = np.convolve(a, b)
    # fold: x^(n+t) = -x^t, so the high half is SUBTRACTED from the low half
    res = full[:n].copy()
    res[: n - 1] -= full[n:]
    return res % q


def mul_loop(a: Poly, b: Poly, q: int) -> Poly:
    """Same as mul, written as the explicit double loop (slow, for reading)."""
    n = len(a)
    res = [0] * n
    for i in range(n):
        for j in range(n):
            if i + j < n:
                res[i + j] += int(a[i]) * int(b[j])
            else:                      # x^(i+j) = -x^(i+j-n)
                res[i + j - n] -= int(a[i]) * int(b[j])
    return np.array(res, dtype=np.int64) % q


def x_power(i: int, n: int, q: int) -> Poly:
    """The monomial x^i in R_q (i may be >= n; e.g. x^n -> q-1, i.e. -1)."""
    e = np.zeros(n, dtype=np.int64)
    sign = -1 if (i // n) % 2 else 1
    e[i % n] = sign
    return reduce(e, q)


def sample_uniform(n: int, q: int, rng: np.random.Generator) -> Poly:
    return rng.integers(0, q, size=n, dtype=np.int64)


def sample_ternary(n: int, q: int, rng: np.random.Generator) -> Poly:
    """Coefficients uniform in {-1, 0, 1} (stored mod q)."""
    return reduce(rng.integers(-1, 2, size=n), q)


def sample_cbd(n: int, eta: int, q: int, rng: np.random.Generator) -> Poly:
    """Centered binomial distribution CBD_eta (as in Kyber/ML-KEM).

    Each coefficient = (sum of eta coin flips) - (sum of eta coin flips),
    which lies in [-eta, eta] and is concentrated near 0.  eta = 0 gives the
    zero polynomial: "LWE without noise".
    """
    if eta == 0:
        return np.zeros(n, dtype=np.int64)
    bits = rng.integers(0, 2, size=(2, n, eta))
    return reduce(bits[0].sum(axis=1) - bits[1].sum(axis=1), q)


def inf_norm(a: Poly, q: int) -> int:
    """Largest |coefficient| using the centered representative."""
    return int(np.max(np.abs(centered(a, q)))) if len(a) else 0
