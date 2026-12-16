import numpy as np
from hypothesis import given, settings, strategies as st

from mlwe import expand, kem, poly

# Small-noise parameter sets where the decryption noise bound
#   |e^T r + e2 - s^T e1|  <=  2*n*k*eta^2 + eta
# is strictly below q/4, so decryption can NEVER fail (not just "rarely").
SAFE = [
    (4, 1, 97, 1),
    (8, 1, 97, 1),
    (4, 2, 97, 1),
    (8, 2, 257, 1),
    (2, 4, 97, 1),
    (8, 2, 769, 2),
    (16, 2, 3329, 2),
]


@settings(max_examples=200, deadline=None)
@given(st.sampled_from(SAFE), st.integers(0, 2**32 - 1), st.data())
def test_decrypt_encrypt_roundtrip(params, seed, data):
    n, k, q, eta = params
    assert 2 * n * k * eta * eta + eta < q / 4
    rng = np.random.default_rng(seed)
    pk, sk = kem.keygen(n, k, q, eta, rng)
    m = np.array(data.draw(st.lists(st.integers(0, 1), min_size=n, max_size=n)))
    ct = kem.encrypt(pk, m, rng)
    assert np.array_equal(kem.decrypt(sk, ct, pk.params), m)


@settings(max_examples=50, deadline=None)
@given(st.sampled_from(SAFE), st.integers(0, 2**32 - 1))
def test_noiseless_roundtrip(params, seed):
    n, k, q, _ = params
    rng = np.random.default_rng(seed)
    pk, sk = kem.keygen(n, k, q, 1, rng, noiseless=True)
    m = rng.integers(0, 2, n)
    assert np.array_equal(kem.decrypt(sk, kem.encrypt(pk, m, rng), pk.params), m)


@settings(max_examples=100, deadline=None)
@given(st.sampled_from([(1, 1), (2, 1), (4, 1), (2, 2), (4, 2), (2, 3), (8, 3)]),
       st.integers(0, 2**32 - 1))
def test_expand_matches_module_arithmetic(nk, seed):
    """A_big @ flatten(s) == flatten(A s): the expansion is exactly the same map."""
    n, k = nk
    q = 97
    rng = np.random.default_rng(seed)
    A = rng.integers(0, q, size=(k, k, n))
    s = rng.integers(0, q, size=(k, n))
    lhs = expand.expand_matrix(A, q) @ expand.flatten(s) % q
    rhs = expand.flatten(kem.mat_vec(A, s, q))
    assert np.array_equal(lhs, rhs)


def test_rot_columns_are_x_shifts():
    q, n = 97, 4
    a = np.array([1, 2, 3, 4])
    M = expand.rot(a, q)
    for j in range(n):
        assert np.array_equal(M[:, j], poly.mul(a, poly.x_power(j, n, q), q))
