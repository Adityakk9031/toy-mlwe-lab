"""Textbook LLL lattice reduction (Lenstra-Lenstra-Lovasz, 1982), plus BKZ.

Input : integer basis B, one basis vector per ROW (shape D x D').
Output: a basis of the SAME lattice whose vectors are short and nearly
        orthogonal.  The first row is guaranteed to be within a factor
        ~(4/3)^((D-1)/2) of the shortest vector, and is usually much better.

We keep the Gram-Schmidt (GS) data in floating point:
    Bs_norm[i] = ||b*_i||^2        (b*_i = part of b_i orthogonal to b_0..b_{i-1})
    mu[i, j]   = <b_i, b*_j> / ||b*_j||^2   for j < i
so that  b_i = b*_i + sum_{j<i} mu[i, j] b*_j.

Two moves, applied to the "current" index k:

1. SIZE REDUCTION.  For j = k-1 down to 0: if |mu[k, j]| > 1/2, subtract
   r = round(mu[k, j]) copies of b_j from b_k.  This is like one step of the
   Euclidean algorithm: it makes b_k shorter without changing the lattice
   (an integer row operation) and without changing any b*_i.

2. LOVASZ CONDITION / SWAP.  Check
       ||b*_k||^2 >= (delta - mu[k, k-1]^2) * ||b*_{k-1}||^2
   If it holds, b_k is "long enough" in its new direction: move on (k += 1).
   If it fails, b_k would make a shorter GS vector in position k-1, so SWAP
   b_k and b_{k-1}, update the GS data, and step back (k -= 1).  Each swap
   shrinks a potential function by a factor delta, so it terminates.

Floating-point GS is fine for the small dimensions (<= ~60) and small entries
used here; serious implementations (fplll) manage precision far more
carefully.  `deadline` lets callers impose a wall-clock timeout.
"""
from __future__ import annotations

import time

import numpy as np


class LLLTimeout(Exception):
    pass


def gram_schmidt(B: np.ndarray):
    """Return (mu, Bs_norm) for the rows of B (float64)."""
    B = B.astype(np.float64)
    D = B.shape[0]
    Bs = np.zeros_like(B)
    mu = np.zeros((D, D))
    Bs_norm = np.zeros(D)
    for i in range(D):
        v = B[i].copy()
        for j in range(i):
            mu[i, j] = B[i] @ Bs[j] / Bs_norm[j]
            v -= mu[i, j] * Bs[j]
        Bs[i] = v
        Bs_norm[i] = v @ v
    return mu, Bs_norm


def lll(B: np.ndarray, delta: float = 0.99, deadline: float | None = None,
        stats: dict | None = None) -> np.ndarray:
    B = np.array(B, dtype=np.int64)
    D = B.shape[0]
    mu, Bs_norm = gram_schmidt(B)
    swaps = 0
    k = 1
    while k < D:
        # ---- 1. size-reduce b_k against b_{k-1}, ..., b_0 ----
        for j in range(k - 1, -1, -1):
            m_kj = mu[k, j]
            # nearest integer; any consistent tie-break is fine for LLL
            r = int(m_kj + 0.5) if m_kj >= 0 else -int(0.5 - m_kj)
            if r != 0:
                B[k] -= r * B[j]
                mu[k, :j] -= r * mu[j, :j]
                mu[k, j] -= r

        # ---- 2. Lovasz condition ----
        if Bs_norm[k] >= (delta - mu[k, k - 1] ** 2) * Bs_norm[k - 1]:
            k += 1
            continue

        # ---- swap b_k <-> b_{k-1} and update GS data (Cohen, Alg. 2.6.3) ----
        swaps += 1
        if deadline is not None and swaps % 64 == 0 and time.perf_counter() > deadline:
            raise LLLTimeout(f"LLL timed out after {swaps} swaps")
        m = mu[k, k - 1]
        new_norm_km1 = Bs_norm[k] + m * m * Bs_norm[k - 1]   # ||new b*_{k-1}||^2
        mu[k, k - 1] = m * Bs_norm[k - 1] / new_norm_km1
        Bs_norm[k] = Bs_norm[k - 1] * Bs_norm[k] / new_norm_km1
        Bs_norm[k - 1] = new_norm_km1
        B[[k - 1, k]] = B[[k, k - 1]]
        mu[[k - 1, k], :k - 1] = mu[[k, k - 1], :k - 1]
        # rows below k: their coefficients on the two swapped GS directions mix
        t = mu[k + 1:, k].copy()
        mu[k + 1:, k] = mu[k + 1:, k - 1] - m * t
        mu[k + 1:, k - 1] = t + mu[k, k - 1] * mu[k + 1:, k]
        k = max(k - 1, 1)

    if stats is not None:
        stats["swaps"] = swaps
    return B


def is_lll_reduced(B: np.ndarray, delta: float = 0.99, eps: float = 1e-6) -> bool:
    mu, Bs_norm = gram_schmidt(B)
    D = B.shape[0]
    for i in range(1, D):
        if np.any(np.abs(mu[i, :i]) > 0.5 + eps):
            return False
        if Bs_norm[i] < (delta - mu[i, i - 1] ** 2) * Bs_norm[i - 1] - eps:
            return False
    return True


# ===================================================================
# BKZ (Block Korkine-Zolotarev) -- Schnorr & Euchner, 1994
# ===================================================================
#
# LLL only ever looks at TWO consecutive basis vectors at a time (the Lovasz
# condition compares ||b*_k|| with ||b*_{k-1}||).  That is why its output
# quality is fixed: the first vector is off by roughly 1.02^D.
#
# BKZ-beta looks at beta consecutive vectors at a time.  For each position k
# it takes the "projected block" -- the vectors b_k .. b_j (j = k+beta-1)
# projected orthogonally to everything before them -- and finds the TRUE
# shortest vector of that beta-dimensional lattice by exhaustive enumeration.
# If that vector is shorter than the current b*_k, it gets inserted at k.
#
# So beta is a dial between the two extremes:
#     beta = 2   -> plain LLL (cheap, weak)
#     beta = D   -> exact shortest vector of the whole lattice (perfect, hopeless)
# Quality improves roughly like beta^(1/beta) per step, while the enumeration
# cost grows like beta^(beta/8) -- super-exponential in beta.  THIS is the
# exchange rate that sets the security of real lattice schemes: an attack
# needs some beta to succeed, and that beta costs about 2^(0.29 beta) in the
# best known implementations.  Experiment 06 measures the left-hand side of
# that trade on our toy instances.


class _EnumBudget(Exception):
    """Internal: the node budget for one enumeration ran out."""


def _enumerate_block(mu_loc, B_loc, radius2: float, max_nodes: int,
                     deadline: float | None):
    """Shortest nonzero vector of a projected block, by depth-first search.

    The block lattice is  { sum_a x_a b_a : x in Z^m }, and projected onto the
    orthogonal complement of everything before it its squared length is

        sum_a  c_a^2 * B_loc[a]      where  c_a = x_a + sum_{b>a} x_b mu_loc[b][a]

    We choose x_{m-1} first, then x_{m-2}, and so on.  Once x_{m-1}..x_{a+1}
    are fixed, c_a is minimised by taking x_a as close as possible to

        center_a = -sum_{b>a} x_b * mu_loc[b][a]

    so we try round(center_a), then step outward in both directions.  Because
    the cost is a parabola in x_a, as soon as one direction exceeds the current
    best we can stop going that way (that is the pruning).

    Returns the integer coefficient vector x of the best vector strictly
    shorter than sqrt(radius2), or None if no such vector exists.
    """
    m = len(B_loc)
    x = [0] * m
    best_x = [None]
    best = [radius2]
    nodes = [0]

    def descend(a: int, partial: float) -> None:
        nodes[0] += 1
        if nodes[0] > max_nodes:
            raise _EnumBudget
        if deadline is not None and nodes[0] % 4096 == 0 and time.perf_counter() > deadline:
            raise LLLTimeout("BKZ enumeration timed out")

        center = 0.0
        for b in range(a + 1, m):
            if x[b]:
                center -= x[b] * mu_loc[b][a]

        hi = int(round(center))
        lo = hi - 1
        hi_live = lo_live = True
        # at the top level the vector and its negation are equivalent
        if a == m - 1:
            lo_live = False
        while hi_live or lo_live:
            for xa, is_hi in ((hi, True), (lo, False)):
                if not (hi_live if is_hi else lo_live):
                    continue
                d = xa - center
                cost = partial + d * d * B_loc[a]
                if cost >= best[0]:
                    if is_hi:
                        hi_live = False
                    else:
                        lo_live = False
                    continue
                x[a] = xa
                if a == 0:
                    if any(x):  # the zero vector does not count
                        best[0] = cost
                        best_x[0] = list(x)
                else:
                    descend(a - 1, cost)
                x[a] = 0
                if is_hi:
                    hi += 1
                else:
                    lo -= 1

    try:
        descend(m - 1, 0.0)
    except _EnumBudget:
        pass  # keep whatever we found before running out of budget
    return best_x[0]


def _xgcd(a: int, b: int):
    """Extended gcd: return (g, u, v) with u*a + v*b == g >= 0."""
    old_r, r = abs(int(a)), abs(int(b))
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        quo = old_r // r
        old_r, r = r, old_r - quo * r
        old_s, s = s, old_s - quo * s
        old_t, t = t, old_t - quo * t
    u = old_s * (1 if a >= 0 else -1)
    v = old_t * (1 if b >= 0 else -1)
    return old_r, u, v


def insert_combination(B: np.ndarray, k: int, x) -> None:
    """In place: make row k equal to sum_a x[a] * B[k+a], keeping the lattice.

    x is primitive (gcd 1) whenever it came from a genuine shortest-vector
    enumeration, because if gcd(x) = g > 1 then x/g would give a g-times
    shorter projected vector.

    We walk j = 1, 2, ... and use a 2x2 unimodular move on the pair of rows
    (k, k+j) that drives x[j] to 0 and accumulates the gcd into x[0], while
    keeping  sum_a x_a * B[k+a]  unchanged.  With  g = u*x_0 + v*x_j:

        B[k]   <-  (x_0/g) * B[k]  +  (x_j/g) * B[k+j]
        B[k+j] <-  -v * B[k]       +  u * B[k+j]

    has determinant u*x_0/g + v*x_j/g = 1, and afterwards x_0 = g, x_j = 0.
    When every x_j has been cleared, x = (1, 0, ..., 0) and row k holds the
    vector we wanted.
    """
    x = [int(v) for v in x]
    for j in range(1, len(x)):
        if x[j] == 0:
            continue
        g, u, v = _xgcd(x[0], x[j])
        p, r = x[0] // g, x[j] // g
        row_k = p * B[k] + r * B[k + j]
        row_j = -v * B[k] + u * B[k + j]
        B[k], B[k + j] = row_k, row_j
        x[0], x[j] = g, 0
    assert abs(x[0]) == 1, f"coefficient vector was not primitive: gcd={x[0]}"
    if x[0] == -1:
        B[k] = -B[k]


def bkz(B: np.ndarray, block_size: int = 20, delta: float = 0.99,
        max_tours: int = 8, deadline: float | None = None,
        max_nodes: int = 400_000, stats: dict | None = None) -> np.ndarray:
    """BKZ-beta reduction.  Falls back to plain LLL for block_size <= 2.

    One "tour" sweeps k = 0 .. D-2.  We stop early when a whole tour makes no
    insertion, which means every block is already Korkine-Zolotarev reduced.
    """
    B = np.array(B, dtype=np.int64)
    D = B.shape[0]
    if block_size <= 2:
        return lll(B, delta=delta, deadline=deadline, stats=stats)

    B = lll(B, delta=delta, deadline=deadline)
    tours = inserts = enums = 0
    for _ in range(max_tours):
        changed = False
        mu, Bs_norm = gram_schmidt(B)
        for k in range(D - 1):
            j = min(k + block_size - 1, D - 1)
            m = j - k + 1
            if m < 2:
                continue
            if deadline is not None and time.perf_counter() > deadline:
                raise LLLTimeout(f"BKZ timed out during tour {tours}")

            mu_loc = [[mu[k + a, k + b] for b in range(m)] for a in range(m)]
            B_loc = [Bs_norm[k + a] for a in range(m)]
            enums += 1
            # only interested in something strictly shorter than today's b*_k
            x = _enumerate_block(mu_loc, B_loc, B_loc[0] * (1.0 - 1e-9),
                                 max_nodes, deadline)
            if x is None:
                continue
            insert_combination(B, k, x)
            # The block is now a valid but ugly basis, so let LLL tidy it.
            # This MUST include the rows before k: reducing only B[k:j+1] in
            # isolation throws away the projection context that made the
            # inserted vector good, and measurably destroys the success rate.
            B[: j + 1] = lll(B[: j + 1], delta=delta, deadline=deadline)
            mu, Bs_norm = gram_schmidt(B)
            inserts += 1
            changed = True
        tours += 1
        if not changed:
            break

    # Insertions only ever re-reduce the prefix B[:j+1], so rows after the
    # last insertion can be left not size-reduced. One final pass makes the
    # returned basis genuinely LLL-reduced, which is what callers expect.
    B = lll(B, delta=delta, deadline=deadline)

    if stats is not None:
        stats.update(tours=tours, inserts=inserts, enums=enums,
                     block_size=block_size)
    return B
