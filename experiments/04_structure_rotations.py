"""Ring structure hands the attacker free samples.

Given ONE Ring-LWE sample (a, b = a*s + e) in R_q = Z_q[x]/(x^n+1), multiply
both sides by the monomial x^i:

    x^i * b  =  (x^i * a) * s  +  x^i * e

So (a_i, b_i) = (x^i a, x^i b) is ANOTHER sample for the SAME secret s, with
noise e_i = x^i e.  Multiplying by x^i just rotates the coefficients and flips
the sign of those that wrap, so e_i has exactly the same coefficients as e up
to sign and order: same size.

In the expanded-matrix view, the n vectors x^i * a are exactly the n columns
of rot(a) (see mlwe/expand.py): the "new" samples were hiding inside the one
sample all along.  Unstructured LWE has no such map: knowing (a, <a,s>+e) tells you
nothing about any other (a', <a',s>+e').
"""
import _common  # noqa: F401
import numpy as np

from mlwe import expand, poly

n, q, eta = 8, 97, 1


def fmt(v):
    return "[" + " ".join(f"{int(x):3d}" for x in poly.centered(v, q)) + "]"


def main():
    rng = np.random.default_rng(4)
    a = poly.sample_uniform(n, q, rng)
    s = poly.sample_cbd(n, eta, q, rng)
    e = poly.sample_cbd(n, eta, q, rng)
    b = poly.add(poly.mul(a, s, q), e, q)
    print(f"One Ring-LWE sample in Z_{q}[x]/(x^{n}+1):  a={fmt(a)}")
    print(f"                                      e={fmt(e)}  (secret noise)\n")
    print(" i | x^i * e (noise of the new sample)        | valid? same size?")
    all_ok = True
    rows = []
    for i in range(n):
        xi = poly.x_power(i, n, q)
        ai, bi = poly.mul(xi, a, q), poly.mul(xi, b, q)
        ei = poly.sub(bi, poly.mul(ai, s, q), q)      # what the noise must be
        valid = np.array_equal(ei, poly.mul(xi, e, q))
        same = sorted(np.abs(poly.centered(ei, q))) == sorted(np.abs(poly.centered(e, q)))
        all_ok &= valid and same
        rows.append(ai)
        print(f"{i:2d} | {fmt(ei)} | {valid} {same}")
    print(f"\nAll {n} rotated samples valid with equally small noise: {all_ok}")

    # Stack the n vectors x^i * a as rows: this is exactly rot(a) transposed.
    M = np.stack(rows)
    rank = np.linalg.matrix_rank(M.astype(float))
    print(f"Rank of the {n} rotated 'a' vectors: {rank}  (ONE sample -> a full {n}x{n} linear system)")
    print(f"Rows x^i*a == columns of expand.rot(a)? {np.array_equal(M, expand.rot(a, q).T)}")

    print("""
Why this matters
----------------
* Plain LWE: every sample (a, <a,s>+e) costs the attacker one query. Nothing
  relates two samples except that they share s.
* Ring-LWE: one sample is secretly n samples, obtained FOR FREE by the ring
  automorphism-like action of x. The whole problem is equivariant under
  multiplication by units and under the Galois maps x -> x^j (j odd).
* Structured attacks (and the Nov 30 2026 quantum algorithm for module lattices)
  live on this kind of algebraic handle: symmetries, ideals, units, subfields,
  that a random lattice simply does not have.
* In Module-LWE, the free action is still there inside each ring element,
  but the k x k matrix A over R_q is unstructured.  Raising k (as ML-KEM does)
  adds 'unstructured' dimensions that these handles do not reach. That is an
  intuition (not a proof) for why the published cost is exponential in poly(k).
""")


if __name__ == "__main__":
    main()
