"""Forget the ring structure: turn Module-LWE into plain LWE.

Multiplication by a fixed polynomial a(x) is a LINEAR map on coefficient
vectors.  Its matrix rot(a) is n x n, and column j is the coefficient vector
of a(x) * x^j.  Because x^n = -1, each step "x^j -> x^(j+1)" shifts the
column down by one and the coefficient that falls off the bottom comes back
on top with a MINUS sign (negacyclic):

    a = (a0, a1, a2, a3), n = 4

            col0  col1  col2  col3
    rot(a) = [ a0  -a3   -a2   -a1 ]
             [ a1   a0   -a3   -a2 ]
             [ a2   a1    a0   -a3 ]
             [ a3   a2    a1    a0 ]

A k x k module matrix of polynomials becomes a (n*k) x (n*k) integer matrix
made of k*k such blocks, and a module vector becomes a flat vector of n*k
integers.  Then  b = A s + e  over R_q^k  is literally  b = A_big s + e  mod q.

Note how few numbers A_big really depends on: n*k*k, not (n*k)^2.  That
redundancy IS the structure (see experiments/04_structure_rotations.py).
"""
from __future__ import annotations

import numpy as np


def rot(a: np.ndarray, q: int) -> np.ndarray:
    """n x n negacyclic matrix M with M @ s == coeffs(a * s) mod q."""
    a = np.asarray(a, dtype=np.int64)
    n = len(a)
    M = np.zeros((n, n), dtype=np.int64)
    col = a.copy()
    for j in range(n):
        M[:, j] = col
        # multiply by x: shift down, wrap the top with a minus sign
        col = np.concatenate(([-col[-1]], col[:-1]))
    return M % q


def expand_matrix(A: np.ndarray, q: int) -> np.ndarray:
    """(k, k, n) module matrix -> (n*k, n*k) integer matrix of negacyclic blocks."""
    k, k2, n = A.shape
    big = np.zeros((n * k, n * k2), dtype=np.int64)
    for i in range(k):
        for j in range(k2):
            big[i * n:(i + 1) * n, j * n:(j + 1) * n] = rot(A[i, j], q)
    return big


def flatten(v: np.ndarray) -> np.ndarray:
    """(k, n) module vector -> length n*k integer vector."""
    return np.asarray(v, dtype=np.int64).reshape(-1)


def unflatten(v: np.ndarray, k: int, n: int) -> np.ndarray:
    return np.asarray(v, dtype=np.int64).reshape(k, n)
