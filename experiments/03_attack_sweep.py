"""Primal (Kannan embedding + LLL) attack sweep over total dimension d = n*k.

Two noise settings:
  easy : q=97, eta=1  -- the planted (e,s,1) is far below the Gaussian heuristic;
                         LLL always finds it, so this isolates the COST growth.
  hard : q=37, eta=2  -- the gap (Gaussian heuristic / ||(e,s,1)||) stays
                         around 1.2-1.4 for every d, but LLL's approximation
                         factor grows like ~1.02^(2d+1), so SUCCESS collapses
                         once d is big enough.
For each d we try the splits k in {1, 2, 4} (n = d/k), 3 trials each.
"""
import json
import math
import os
import time

import _common
import matplotlib.pyplot as plt
import numpy as np

from mlwe import attack, kem

DIMS = [4, 8, 12, 16, 20, 24]
RANKS = [1, 2, 4]
TRIALS = 3
TIMEOUT = 20.0
SETTINGS = {"easy (q=97, eta=1)": (97, 1), "hard (q=37, eta=2)": (37, 2)}


def gap(d, q, eta):
    """GH / expected ||(e, s, 1)||: >1 means the secret vector stands out."""
    var = eta / 2  # variance of CBD_eta
    D = 2 * d + 1
    return attack.gaussian_heuristic(D, d * math.log(q)) / math.sqrt(2 * d * var + 1)


def main():
    t_all = time.perf_counter()
    rows = []
    print(f"{'setting':20s} {'d':>3s} {'n':>3s} {'k':>2s} {'gap':>5s} {'success':>8s} {'mean time':>10s}")
    for sname, (q, eta) in SETTINGS.items():
        for d in DIMS:
            for k in RANKS:
                if d % k:
                    continue
                n = d // k
                succ, other, times = 0, 0, []
                for t in range(TRIALS):
                    rng = np.random.default_rng(10_000 * d + 100 * k + t + 7 * q)
                    pk, s = kem.keygen(n, k, q, eta, rng)
                    res = attack.primal_embedding_attack(pk, timeout=TIMEOUT, use_fpylll=False)
                    ok = res.success and np.array_equal(res.s, attack.centered(s.reshape(-1), q))
                    succ += ok
                    other += res.success and not ok   # a different small (s', e') -- ambiguity, not luck
                    times.append(res.seconds)
                g = gap(d, q, eta)
                rows.append(dict(setting=sname, q=q, eta=eta, d=d, n=n, k=k, gap=g,
                                 success=succ, other=other, trials=TRIALS,
                                 mean_time=float(np.mean(times))))
                print(f"{sname:20s} {d:3d} {n:3d} {k:2d} {g:5.2f} {succ:>5d}/{TRIALS} {np.mean(times):9.3f}s"
                      + (f"  ({other} other small solutions)" if other else ""), flush=True)

    with open(os.path.join(_common.PLOTS, "attack_sweep.json"), "w") as f:
        json.dump(rows, f, indent=1)

    # ---- plot 1: time and success vs d (averaged over splits) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for (sname, _), color in zip(SETTINGS.items(), ["#2a6fdb", "#d1495b"]):
        mt = [np.mean([r["mean_time"] for r in rows if r["setting"] == sname and r["d"] == d]) for d in DIMS]
        sr = [sum(r["success"] for r in rows if r["setting"] == sname and r["d"] == d)
              / sum(r["trials"] for r in rows if r["setting"] == sname and r["d"] == d) for d in DIMS]
        ax1.plot(DIMS, mt, "o-", color=color, label=sname)
        ax2.plot(DIMS, sr, "o-", color=color, label=sname)
    ax1.set_yscale("log")
    ax1.set_xlabel("total dimension d = n*k")
    ax1.set_ylabel("mean attack time (s, log scale)")
    ax1.set_title("Cost grows with d = n*k")
    ax2.set_xlabel("total dimension d = n*k")
    ax2.set_ylabel("success rate")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_title("Success collapses when the gap is small")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Primal embedding attack (Kannan + numpy LLL), lattice dimension 2d+1")
    fig.tight_layout()
    fig.savefig(os.path.join(_common.PLOTS, "attack_time_vs_dim.png"), dpi=120)

    # ---- plot 2: split comparison ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    width = 0.8
    for ax, sname in zip(axes, SETTINGS):
        for i, (k, color) in enumerate(zip(RANKS, ["#2a6fdb", "#f2a541", "#3c9d5d"])):
            xs, ys, labels = [], [], []
            for r in rows:
                if r["setting"] == sname and r["k"] == k:
                    xs.append(r["d"] + (i - 1) * width)
                    ys.append(r["mean_time"])
                    labels.append(f"{r['success']}/{r['trials']}")
            ax.bar(xs, ys, width=width, color=color, label=f"k={k} (n=d/{k})")
            for x, y, lab in zip(xs, ys, labels):
                ax.text(x, y * 1.05, lab, ha="center", va="bottom", fontsize=6, rotation=90)
        ax.set_yscale("log")
        ax.set_title(sname)
        ax.set_xlabel("total dimension d = n*k   (labels: successes)")
        ax.set_ylabel("mean attack time (s)")
        ax.set_xticks(DIMS)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Same d, different (n, k) split: the generic attack only sees n*k")
    fig.tight_layout()
    fig.savefig(os.path.join(_common.PLOTS, "split_comparison.png"), dpi=120)
    print(f"\nsaved plots/attack_time_vs_dim.png, plots/split_comparison.png  (total {time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
