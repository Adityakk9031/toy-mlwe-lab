"""Growth curves: polynomial, quasi-polynomial, sub-exponential, exponential.

Plots log2 of  n^3,  n^(log2 n),  2^sqrt(n),  2^n  for n up to 4096.
Then a "galactic" illustration: an algorithm costing C * n^(log2 n) with a
huge constant C vs. one costing 2^(n/c) -- the asymptotically faster one can
lose at every size anyone actually uses.
"""
import os

import _common
import matplotlib.pyplot as plt
import numpy as np


def main():
    n = np.unique(np.round(np.logspace(1, 12, 400, base=2)).astype(int))
    ln = np.log2(n)
    curves = {
        "n^3  (polynomial)": 3 * ln,
        "n^(log2 n)  (quasi-polynomial)": ln * ln,
        "2^sqrt(n)  (sub-exponential)": np.sqrt(n),
        "2^n  (exponential)": n.astype(float),
    }
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for (label, y), c in zip(curves.items(), ["#3c9d5d", "#2a6fdb", "#f2a541", "#d1495b"]):
        ax.plot(n, y, label=label, color=c, lw=2)

    # A galactic example: quasi-poly with a 2^200 constant vs a 2^(n/2) method
    galactic = 200 + ln * ln
    ax.plot(n, galactic, "--", color="#2a6fdb", lw=1.5, label="2^200 * n^(log2 n)  ('galactic' constant)")
    ax.axvline(256, color="gray", ls=":", lw=1)
    ax.text(262, 372, "n = 256\n(ML-KEM ring degree)", fontsize=8, color="gray")
    ax.axhline(128, color="gray", ls=":", lw=1)
    ax.text(12, 132, "2^128: 'secure' threshold", fontsize=8, color="gray")

    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 400)
    ax.set_xlabel("n (log scale)")
    ax.set_ylabel("log2(cost)")
    ax.set_title("Asymptotics vs reality: who wins depends on where you stand")
    ax.annotate(
        "'Galactic' algorithm: asymptotically faster,\n"
        "but hidden constants (and, for module lattices,\n"
        "terms exponential in poly(rank k)) make it slower\n"
        "than existing attacks at every practical size.\n"
        "ML-KEM fixes n = 256 and grows k, so 'n -> infinity'\n"
        "is not the direction it scales in.",
        xy=(256, 200 + 64), xytext=(20, 300), fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#2a6fdb"),
        bbox=dict(boxstyle="round", fc="white", ec="#2a6fdb"))
    ax.legend(fontsize=8, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(_common.PLOTS, "growth.png")
    fig.savefig(out, dpi=120)

    print("log2(cost) at selected n:")
    print(f"{'n':>6s} " + " ".join(f"{k.split()[0]:>12s}" for k in curves))
    for m in [16, 64, 256, 1024, 4096]:
        l = np.log2(m)
        print(f"{m:6d} {3*l:12.1f} {l*l:12.1f} {np.sqrt(m):12.1f} {float(m):12.1f}")
    # (log2 n)^2 < sqrt(n)  <=>  n > 2^16 (for n > 16)
    print("\nNote: the quasi-polynomial n^(log2 n) is WORSE than 2^sqrt(n) for every 16 < n < 65536;")
    print("it only wins for n > 2^16 = 65536. 'Asymptotically faster' can mean 'faster only off the chart'.")
    print("saved plots/growth.png")


if __name__ == "__main__":
    main()
