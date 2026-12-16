"""1000 random encrypt/decrypt trials per parameter set; print failure rates.

Decryption sees  m*round(q/2) + (e^T r + e2 - s^T e1).  A bit flips when that
noise exceeds q/4.  The noise is a sum of ~2*n*k small products, so it grows
like sqrt(n*k)*eta^2: correctness needs q to be large relative to the noise.
"""
import time

import _common  # noqa: F401
import numpy as np

from mlwe import kem

PARAM_SETS = [
    # (label, n, k, q, eta)
    ("tiny          ", 8, 2, 97, 1),
    ("small         ", 16, 2, 257, 1),
    ("medium        ", 64, 3, 769, 2),
    ("ML-KEM-512-ish", 256, 2, 3329, 3),   # no compression, so this is LESS noisy than real ML-KEM
    ("attack-tuned  ", 8, 2, 37, 2),       # the 'hard' setting from experiment 03
    ("too noisy     ", 64, 2, 97, 2),
]
TRIALS = 1000


def main():
    rng = np.random.default_rng(2026)
    print(f"{'set':16s} {'n':>4s} {'k':>2s} {'q':>5s} {'eta':>3s} | {'bit err rate':>12s} {'msg fail rate':>13s}  time")
    for label, n, k, q, eta in PARAM_SETS:
        t0 = time.perf_counter()
        bad_bits = bad_msgs = 0
        pk, sk = kem.keygen(n, k, q, eta, rng)
        for t in range(TRIALS):
            if t % 100 == 0:  # fresh key every 100 messages
                pk, sk = kem.keygen(n, k, q, eta, rng)
            m = rng.integers(0, 2, n)
            out = kem.decrypt(sk, kem.encrypt(pk, m, rng), pk.params)
            wrong = int(np.sum(out != m))
            bad_bits += wrong
            bad_msgs += wrong > 0
        print(f"{label:16s} {n:4d} {k:2d} {q:5d} {eta:3d} | "
              f"{bad_bits / (TRIALS * n):12.5f} {bad_msgs / TRIALS:13.3f}  {time.perf_counter() - t0:4.1f}s")


if __name__ == "__main__":
    main()
