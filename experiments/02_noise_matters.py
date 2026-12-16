"""Same instance (same A, same s) with eta=0 and with eta=1.

eta=0 : b = A s exactly. Gaussian elimination mod q returns s instantly.
eta=1 : b = A s + e. Elimination returns A^-1 b = s + A^-1 e, and A^-1 turns
        the tiny e into a random-looking vector: the "solution" is garbage.
"""
import _common  # noqa: F401
import numpy as np

from mlwe import attack, expand, kem, poly

n, k, q = 8, 2, 97


def show(v, label):
    print(f"  {label:28s} {' '.join(f'{int(x):3d}' for x in v)}")


def main():
    rng = np.random.default_rng(3)
    while True:
        A = rng.integers(0, q, size=(k, k, n))
        if attack.solve_mod_q(expand.expand_matrix(A, q), np.zeros(n * k), q) is not None:
            break
    s = np.stack([poly.sample_cbd(n, 1, q, rng) for _ in range(k)])
    e = np.stack([poly.sample_cbd(n, 1, q, rng) for _ in range(k)])
    s_flat = attack.centered(expand.flatten(s), q)
    print(f"Module-LWE with n={n}, k={k} (d = n*k = {n*k} unknowns), q={q}")
    show(s_flat, "true secret s")

    for eta, err in [(0, np.zeros_like(e)), (1, e)]:
        b = (kem.mat_vec(A, s, q) + err) % q
        pk = kem.PublicKey(A, b, kem.Params(n, k, q, eta))
        res = attack.gaussian_elim_attack(pk, bound=1)
        print(f"\n--- eta = {eta} {'(no noise)' if eta == 0 else '(noise in {-1,0,1})'} ---")
        show(attack.centered(expand.flatten(err), q), "noise e")
        show(res.s, "Gaussian elimination gives")
        match = np.array_equal(res.s, s_flat)
        print(f"  recovered == s ? {match}   small? {res.success}   ({res.seconds*1e3:.2f} ms)")
        if eta == 1:
            diff = attack.centered(res.s - s_flat, q)
            print(f"  max |A^-1 e| = {np.max(np.abs(diff))}  (out of a possible {q//2}): the tiny noise was amplified to near-uniform")

    print("\nConclusion: without noise LWE is just linear algebra. The noise is the whole source of hardness.")


if __name__ == "__main__":
    main()
