"""Two classical attacks on (toy) Module-LWE, both after expand.py has turned
the module instance into plain LWE:  b = A s + e (mod q),  A is d x d, d = n*k.

(1) gaussian_elim_attack -- if e = 0, b = A s is just a linear system mod q.
    Solve it.  Instant.  With e != 0 it returns A^-1 b = s + A^-1 e, and A^-1
    smears the small e into a uniformly random-looking vector: garbage.

(2) primal_embedding_attack -- the "Kannan embedding" (in the Bai-Galbraith
    form that also puts s in the short vector).  Build the lattice with row basis

            [  q*I_d     0     0 ]     d rows
        B = [ -A^T      I_d    0 ]     d rows
            [  b^T       0     1 ]     1 row        (dimension D = 2d + 1)

    Take the integer combination  (w) * [q I] + (s^T) * [-A^T I 0] + 1 * [b 0 1]:
        first d coords : b - A s + q w  =  e  (choose w to undo the mod q)
        next  d coords : s
        last coord     : 1
    So v = (e, s, 1) is IN the lattice and has tiny entries (|.| <= eta).
    A "typical" lattice vector of this lattice has length about the Gaussian
    heuristic  sqrt(D / (2 pi e)) * q^(d/D),  much bigger than ||v||.  This
    unusually short vector is what lattice reduction finds (unique-SVP).
    Read s off the middle block and verify that b - A s mod q is small.

    Pass block_size > 2 to reduce with our BKZ instead of plain LLL; see
    experiments/06_block_size.py for what that buys and what it costs.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import expand, lll as lll_mod

try:  # optional, only if already installed
    from fpylll import BKZ as _BKZ, IntegerMatrix as _IM, LLL as _FLLL  # type: ignore
    HAVE_FPYLLL = True
except Exception:  # pragma: no cover
    HAVE_FPYLLL = False


# ------------------------------------------------------------------ helpers

def _inv_mod(a: int, q: int) -> int:
    return pow(int(a), -1, q)


def solve_mod_q(A: np.ndarray, b: np.ndarray, q: int) -> np.ndarray | None:
    """Solve A x = b (mod prime q) by Gauss-Jordan elimination; None if singular."""
    A = np.array(A, dtype=np.int64) % q
    b = np.array(b, dtype=np.int64) % q
    d = A.shape[0]
    M = np.concatenate([A, b[:, None]], axis=1)
    for col in range(d):
        piv = next((r for r in range(col, d) if M[r, col] != 0), None)
        if piv is None:
            return None
        M[[col, piv]] = M[[piv, col]]
        M[col] = M[col] * _inv_mod(M[col, col], q) % q
        for r in range(d):
            if r != col and M[r, col]:
                M[r] = (M[r] - M[r, col] * M[col]) % q
    return M[:, -1]


def centered(v: np.ndarray, q: int) -> np.ndarray:
    v = np.mod(v, q)
    return np.where(v > q // 2, v - q, v)


def _instance(pk):
    """Module public key -> (A_big, b_flat, q, d)."""
    q = pk.params.q
    A_big = expand.expand_matrix(pk.A, q)
    b_flat = expand.flatten(pk.b)
    return A_big, b_flat, q, A_big.shape[1]


def looks_like_secret(A_big, b_flat, s_cand, q, bound) -> bool:
    """Accept s_cand iff it is small AND b - A s_cand is small (the LWE promise)."""
    if s_cand is None:
        return False
    s_c = centered(s_cand, q)
    e_c = centered(b_flat - A_big @ s_c, q)
    return bool(np.max(np.abs(s_c)) <= bound and np.max(np.abs(e_c)) <= bound)


# ------------------------------------------------------------------ attack 1

@dataclass
class AttackResult:
    success: bool                 # verified: small s and small residual
    s: np.ndarray | None          # recovered secret (flat, centered) or None
    seconds: float
    note: str = ""
    extra: dict = field(default_factory=dict)


def gaussian_elim_attack(pk, bound: int | None = None) -> AttackResult:
    t0 = time.perf_counter()
    A_big, b_flat, q, d = _instance(pk)
    bound = max(1, pk.params.eta) if bound is None else bound
    x = solve_mod_q(A_big, b_flat, q)
    dt = time.perf_counter() - t0
    if x is None:
        return AttackResult(False, None, dt, "A is singular mod q")
    x = centered(x, q)
    ok = looks_like_secret(A_big, b_flat, x, q, bound)
    return AttackResult(ok, x, dt, "solution is small" if ok else "solution is NOT small")


# ------------------------------------------------------------------ attack 2

def embedding_basis(A_big: np.ndarray, b_flat: np.ndarray, q: int) -> np.ndarray:
    m, d = A_big.shape
    D = m + d + 1
    B = np.zeros((D, D), dtype=np.int64)
    B[:m, :m] = q * np.eye(m, dtype=np.int64)
    B[m:m + d, :m] = -A_big.T
    B[m:m + d, m:m + d] = np.eye(d, dtype=np.int64)
    B[-1, :m] = b_flat
    B[-1, -1] = 1
    return B


def gaussian_heuristic(D: int, logdet: float) -> float:
    """Expected shortest-vector length of a 'random' lattice of dim D."""
    return math.sqrt(D / (2 * math.pi * math.e)) * math.exp(logdet / D)


def _reduce(B, timeout, use_fpylll, block_size, stats):
    if use_fpylll and HAVE_FPYLLL:  # pragma: no cover - only when installed
        M = _IM.from_matrix(B.tolist())
        _FLLL.reduction(M)
        if block_size and block_size > 2:
            _BKZ.reduction(M, _BKZ.Param(block_size=block_size, max_loops=8))
        stats["backend"] = f"fpylll BKZ-{block_size}" if block_size else "fpylll LLL"
        return np.array([[M[i, j] for j in range(M.ncols)] for i in range(M.nrows)], dtype=np.int64)
    deadline = None if timeout is None else time.perf_counter() + timeout
    if block_size and block_size > 2:
        stats["backend"] = f"numpy BKZ-{block_size}"
        return lll_mod.bkz(B, block_size=block_size, delta=0.99,
                           deadline=deadline, stats=stats)
    stats["backend"] = "numpy LLL"
    return lll_mod.lll(B, delta=0.99, deadline=deadline, stats=stats)


def primal_embedding_attack(pk, timeout: float | None = 30.0, use_fpylll: bool = True,
                            block_size: int = 0) -> AttackResult:
    t0 = time.perf_counter()
    A_big, b_flat, q, d = _instance(pk)
    m = A_big.shape[0]
    bound = max(1, pk.params.eta)
    B = embedding_basis(A_big, b_flat, q)
    stats: dict = {"dim": B.shape[0],
                   "gh": gaussian_heuristic(B.shape[0], m * math.log(q))}
    try:
        R = _reduce(B, timeout, use_fpylll, block_size, stats)
    except lll_mod.LLLTimeout as exc:
        return AttackResult(False, None, time.perf_counter() - t0, f"timeout ({exc})", stats)

    # Look for a reduced row of the form +-(e, s, 1).
    for row in R:
        if abs(row[-1]) != 1:
            continue
        v = row * row[-1]                      # normalise sign so last coord = +1
        s_cand = v[m:m + d]
        if looks_like_secret(A_big, b_flat, s_cand, q, bound):
            stats["short_norm"] = float(np.linalg.norm(v))
            return AttackResult(True, centered(s_cand, q), time.perf_counter() - t0,
                                "found (e, s, 1) in reduced basis", stats)
    stats["first_row_norm"] = float(np.linalg.norm(R[0]))
    return AttackResult(False, None, time.perf_counter() - t0,
                        "reduction finished but no (e, s, 1) vector found", stats)
