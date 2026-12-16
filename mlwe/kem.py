r"""A toy Kyber-like public-key encryption scheme over Module-LWE.

Shapes (numpy int64, coefficients in [0, q)):
    A : (k, k, n)  -- k x k matrix of ring elements (polynomials of degree < n)
    s, e, b : (k, n)  -- length-k vectors of ring elements

    keygen :  b = A s + e          pk = (A, b), sk = s
    encrypt:  u = A^T r + e1       (k ring elements)
              v = b^T r + e2 + round(q/2) * m      (1 ring element, n message bits)
    decrypt:  v - s^T u  =  e^T r + e2 - s^T e1  +  round(q/2) * m
                            \______ small _____/
              each coefficient is close to 0 (bit 0) or close to q/2 (bit 1).

eta = 0 is "LWE without noise": e = e1 = e2 = 0.  Decryption is then exact,
but the secret falls to Gaussian elimination (see attack.py).

Real ML-KEM additionally compresses (u, v), uses the NTT for fast
multiplication, derives A from a seed, and wraps this PKE in a
Fujisaki-Okamoto transform to get a CCA-secure KEM.  We do none of that.

TOY CODE: insecure parameters, not constant-time, for learning only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import poly


@dataclass
class Params:
    n: int  # ring degree:   R_q = Z_q[x]/(x^n + 1)
    k: int  # module rank:   vectors have k ring elements
    q: int  # modulus
    eta: int  # noise: centered binomial CBD_eta (0 = no noise)

    @property
    def dim(self) -> int:
        """Total LWE dimension once you forget the structure: n * k."""
        return self.n * self.k


@dataclass
class PublicKey:
    A: np.ndarray
    b: np.ndarray
    params: Params


# ---------- module (vector/matrix of polynomials) helpers ----------

def mat_vec(A: np.ndarray, s: np.ndarray, q: int) -> np.ndarray:
    """(A s)_i = sum_j A[i][j] * s[j] in R_q."""
    k, _, n = A.shape
    out = np.zeros((k, n), dtype=np.int64)
    for i in range(k):
        for j in range(k):
            out[i] = poly.add(out[i], poly.mul(A[i, j], s[j], q), q)
    return out


def transpose(A: np.ndarray) -> np.ndarray:
    return A.transpose(1, 0, 2).copy()


def dot(a: np.ndarray, b: np.ndarray, q: int) -> np.ndarray:
    """a^T b = sum_j a[j] * b[j] in R_q (a single polynomial)."""
    out = np.zeros(a.shape[1], dtype=np.int64)
    for j in range(a.shape[0]):
        out = poly.add(out, poly.mul(a[j], b[j], q), q)
    return out


def sample_noise_vec(p: Params, rng: np.random.Generator) -> np.ndarray:
    return np.stack([poly.sample_cbd(p.n, p.eta, p.q, rng) for _ in range(p.k)])


# ---------- the scheme ----------

def keygen(n: int, k: int, q: int, eta: int, rng: np.random.Generator | None = None,
           noiseless: bool = False):
    """Return (pk, sk).  noiseless=True forces eta=0 ("LWE without noise")."""
    rng = rng or np.random.default_rng()
    p = Params(n, k, q, 0 if noiseless else eta)
    A = rng.integers(0, q, size=(k, k, n), dtype=np.int64)
    s = sample_noise_vec(p, rng) if p.eta > 0 else _small_secret(p, rng)
    e = sample_noise_vec(p, rng)
    b = (mat_vec(A, s, q) + e) % q
    return PublicKey(A, b, p), s


def _small_secret(p: Params, rng):
    # With eta=0 we still want a nonzero secret to recover: use ternary.
    return np.stack([poly.sample_ternary(p.n, p.q, rng) for _ in range(p.k)])


def encode(m_bits: np.ndarray, q: int) -> np.ndarray:
    """bit -> 0 or round(q/2): the two points farthest apart on the circle Z_q."""
    return (np.asarray(m_bits, dtype=np.int64) * ((q + 1) // 2)) % q


def decode(c: np.ndarray, q: int) -> np.ndarray:
    """Coefficient closer to q/2 than to 0  ->  bit 1."""
    c = poly.centered(c, q)
    return (np.abs(c) > q // 4).astype(np.int64)


def encrypt(pk: PublicKey, m_bits: np.ndarray, rng: np.random.Generator | None = None):
    rng = rng or np.random.default_rng()
    p = pk.params
    r = sample_noise_vec(p, rng) if p.eta > 0 else _small_secret(p, rng)
    e1 = sample_noise_vec(p, rng)
    e2 = poly.sample_cbd(p.n, p.eta, p.q, rng)
    u = (mat_vec(transpose(pk.A), r, p.q) + e1) % p.q
    v = (dot(pk.b, r, p.q) + e2 + encode(m_bits, p.q)) % p.q
    return u, v


def decrypt(sk: np.ndarray, ct, params: Params) -> np.ndarray:
    u, v = ct
    noisy = poly.sub(v, dot(sk, u, params.q), params.q)
    return decode(noisy, params.q)
