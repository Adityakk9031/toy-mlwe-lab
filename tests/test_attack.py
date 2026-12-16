import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from mlwe import attack, kem, lll

SPLITS_UP_TO_12 = [(n, k) for d in (4, 8, 12) for k in (1, 2, 4) if d % k == 0 for n in [d // k]]


@pytest.mark.parametrize("n,k", SPLITS_UP_TO_12)
def test_primal_attack_recovers_s(n, k):
    for seed in range(3):
        rng = np.random.default_rng(100 * n + 10 * k + seed)
        pk, s = kem.keygen(n, k, 97, 1, rng)
        res = attack.primal_embedding_attack(pk, timeout=30, use_fpylll=False)
        assert res.success, res.note
        assert np.array_equal(res.s, attack.centered(s.reshape(-1), 97))


@pytest.mark.parametrize("n,k", [(4, 1), (8, 1), (4, 2), (2, 4), (8, 2), (16, 2)])
def test_gaussian_elimination_breaks_noiseless(n, k):
    for seed in range(10):  # a random A is singular mod q now and then; retry
        rng = np.random.default_rng(1000 * n * k + seed)
        pk, s = kem.keygen(n, k, 97, 1, rng, noiseless=True)
        res = attack.gaussian_elim_attack(pk)
        if res.note != "A is singular mod q":
            break
    assert res.success
    assert np.array_equal(res.s, attack.centered(s.reshape(-1), 97))


def test_gaussian_elimination_fails_with_noise():
    rng = np.random.default_rng(7)
    pk, s = kem.keygen(8, 2, 97, 1, rng)
    res = attack.gaussian_elim_attack(pk)
    assert not res.success


@settings(max_examples=30, deadline=None)
@given(st.integers(2, 10), st.integers(0, 2**32 - 1))
def test_lll_output_is_reduced_basis_of_same_lattice(D, seed):
    rng = np.random.default_rng(seed)
    B = rng.integers(-50, 51, size=(D, D))
    if abs(round(np.linalg.det(B))) == 0:
        return
    R = lll.lll(B)
    assert lll.is_lll_reduced(R)
    # same lattice <=> R = U B with U integral and det U = +-1
    U = np.linalg.solve(B.T.astype(float), R.T.astype(float)).T
    assert np.allclose(U, np.round(U), atol=1e-6)
    assert abs(round(np.linalg.det(np.round(U)))) == 1


# ---------------------------------------------------------------- BKZ

def _same_lattice(B, R):
    """R is a basis of the lattice spanned by B iff R = U B with U unimodular."""
    U = np.linalg.solve(B.T.astype(float), R.T.astype(float)).T
    return np.allclose(U, np.round(U), atol=1e-5) and abs(round(np.linalg.det(np.round(U)))) == 1


@settings(max_examples=25, deadline=None)
@given(st.integers(5, 14), st.integers(0, 2**32 - 1))
def test_bkz_preserves_lattice_and_is_reduced(D, seed):
    rng = np.random.default_rng(seed)
    B = rng.integers(-60, 61, size=(D, D))
    if abs(round(np.linalg.det(B.astype(float)))) == 0:
        return
    R = lll.bkz(B, block_size=min(D, 8))
    assert _same_lattice(B, R)
    assert lll.is_lll_reduced(R)


@settings(max_examples=25, deadline=None)
@given(st.integers(6, 14), st.integers(0, 2**32 - 1))
def test_bkz_never_worse_than_lll(D, seed):
    """BKZ runs LLL first and only ever inserts strictly shorter vectors."""
    rng = np.random.default_rng(seed)
    B = rng.integers(-60, 61, size=(D, D))
    if abs(round(np.linalg.det(B.astype(float)))) == 0:
        return
    n_lll = np.linalg.norm(lll.lll(B)[0])
    n_bkz = np.linalg.norm(lll.bkz(B, block_size=min(D, 10))[0])
    assert n_bkz <= n_lll + 1e-6


@settings(max_examples=40, deadline=None)
@given(st.integers(2, 4), st.integers(0, 2**32 - 1))
def test_enumeration_finds_true_shortest_vector(m, seed):
    """Enumeration vs exhaustive search over a box of coefficients.

    The box is only a valid reference when the best vector it contains does
    not sit on its boundary -- otherwise the true shortest vector may use a
    coefficient the box never tried (it really does: enumeration once beat a
    +-8 box using the coefficient 9). So we always require enumeration to be
    no worse, and require an exact match only when the box did not bind.
    """
    import itertools
    rng = np.random.default_rng(seed)
    B = rng.integers(-15, 16, size=(m, m))
    if abs(round(np.linalg.det(B.astype(float)))) == 0:
        return
    B = lll.lll(B)  # reduced basis => the optimum uses small coefficients
    mu, Bs = lll.gram_schmidt(B)
    # block starting at 0 => no projection => this is the real shortest vector
    mu_loc = [[mu[a, b] for b in range(m)] for a in range(m)]
    LIM = 8
    best_x, brute = None, float("inf")
    for xx in itertools.product(range(-LIM, LIM + 1), repeat=m):
        if not any(xx):
            continue
        v = np.array(xx) @ B
        nv = float(v @ v)
        if nv < brute:
            brute, best_x = nv, xx

    x = lll._enumerate_block(mu_loc, list(Bs), 1e18, 10 ** 7, None)
    assert x is not None and any(x)
    got = float((np.array(x) @ B) @ (np.array(x) @ B))
    assert got <= brute + 1e-6, "enumeration returned something longer than a known vector"
    if max(abs(c) for c in best_x) < LIM:  # the box did not bind
        assert abs(got - brute) < 1e-6


@settings(max_examples=40, deadline=None)
@given(st.integers(2, 6), st.integers(0, 2**32 - 1))
def test_insert_combination_sets_row_and_keeps_lattice(D, seed):
    rng = np.random.default_rng(seed)
    B = rng.integers(-30, 31, size=(D, D))
    if abs(round(np.linalg.det(B.astype(float)))) == 0:
        return
    x = rng.integers(-4, 5, size=D)
    g = np.gcd.reduce(np.abs(x))
    if g != 1:  # insert_combination requires a primitive coefficient vector
        return
    want = x @ B
    R = B.copy()
    lll.insert_combination(R, 0, x)
    assert np.array_equal(R[0], want)
    assert _same_lattice(B, R)


def test_bkz_beats_lll_on_d24_hard_instance():
    """The headline: block size cracks what plain LLL cannot."""
    q, eta, d = 37, 2, 24
    wins = {2: 0, 8: 0}
    for beta in wins:
        for t in range(3):
            rng = np.random.default_rng(10_000 * d + 100 + t + 7 * q)
            pk, s = kem.keygen(d, 1, q, eta, rng)
            res = attack.primal_embedding_attack(pk, timeout=90, use_fpylll=False,
                                                 block_size=beta)
            wins[beta] += res.success and np.array_equal(res.s, attack.centered(s.reshape(-1), q))
    assert wins[8] == 3, f"BKZ-8 should break all 3, got {wins[8]}"
    assert wins[8] > wins[2], f"BKZ-8 ({wins[8]}) should beat LLL ({wins[2]})"
