# toy-mlwe-lab

A tiny Module-LWE playground. It gives you a toy Kyber-like encryption scheme where **you** choose the ring degree `n` and the module rank `k`, a classical lattice attack (LLL **and** BKZ) that breaks small instances, and six experiments that show *why* lattice crypto is hard and *where* structure could help an attacker.

> ## ⚠️ Disclaimer
> This is a **toy, insecure, educational** implementation. The parameters are tiny on purpose, nothing is constant-time, the randomness is `numpy`'s, and there is no compression, no NTT, and no Fujisaki–Okamoto transform. **Never use any of this to protect real data.** Use a vetted ML-KEM (FIPS 203) library for that.

---

## How to run

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
bash run_all.sh
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. `run_all.sh` finds `.venv/Scripts/python.exe` by itself, so `bash run_all.sh` works from Git Bash.

Dependencies are numpy, matplotlib, pytest and hypothesis. Lattice reduction is selected like this:

```python
attack.primal_embedding_attack(pk, block_size=0)   # our LLL
attack.primal_embedding_attack(pk, block_size=16)  # our BKZ-16
```

If `fpylll` happens to be installed, pass `use_fpylll=True` to use its (far faster) LLL/BKZ instead. **Every number in this README came from our own pure-numpy `mlwe/lll.py`; fpylll was not installed, so that code path is untested.**

The **whole run (34 tests plus all 6 experiments) took 91 s** on a laptop. Timings below are from that one run; absolute seconds vary a lot with machine load, but the success/failure counts are deterministic given the fixed seeds.

```
mlwe/poly.py      Z_q[x]/(x^n+1): add/sub/mul (negacyclic), centering, CBD/ternary noise
mlwe/kem.py       toy Kyber-like PKE: keygen / encrypt / decrypt, eta=0 "no-noise" mode
mlwe/expand.py    module matrix  ->  (n*k) x (n*k) integer matrix of negacyclic blocks
mlwe/lll.py       textbook LLL (delta = 0.99) AND BKZ-beta with Schnorr-Euchner
                  enumeration, float Gram-Schmidt, with a timeout
mlwe/attack.py    Gaussian elimination attack + Kannan-embedding primal attack
experiments/0*.py the six experiments below
tests/            hypothesis property tests: ring laws, decrypt(encrypt(m)) = m, attacks
```

---

## LWE, Ring-LWE and Module-LWE in plain English

**LWE (Learning With Errors).** There is a secret vector `s` of `d` small integers. You are given a random matrix `A` and `b = A·s + e (mod q)`, where `e` is a vector of *small random errors*. Find `s`.
Without `e` this is high-school linear algebra (Gaussian elimination). With `e` it becomes a *noisy* linear system, and the best known algorithms (classical or quantum) take time exponential in `d`. Experiment 02 shows exactly this.

**Ring-LWE.** Storing a random `d × d` matrix is expensive. Instead, let every number be a *polynomial* in `R_q = Z_q[x]/(x^n + 1)`. One ring element `a` represents a whole `n × n` matrix, `rot(a)`, built from just `n` numbers. That is compact and fast, but the matrix is now highly *structured*.

**Module-LWE.** This is the middle ground. Use a small `k × k` matrix whose entries are ring elements. Within each block there is ring structure; across blocks the matrix is unstructured. Total LWE dimension: `d = n · k`.

### Degree `n` vs rank `k`

```
                 Module-LWE:  b = A · s + e      over  R_q = Z_q[x]/(x^n + 1)

     A  (k x k matrix of ring elements)        s (k ring elts)     each ring element
   +--------+--------+--------+                +--------+          = n coefficients
   | a_11   | a_12   | a_13   |                |  s_1   |          +--+--+-- ... --+
   +--------+--------+--------+                +--------+          |c0|c1|c2| ... |c_{n-1}|
   | a_21   | a_22   | a_23   |     x          |  s_2   |          +--+--+-- ... --+
   +--------+--------+--------+                +--------+
   | a_31   | a_32   | a_33   |                |  s_3   |          k = module RANK  (how many blocks)
   +--------+--------+--------+                +--------+          n = ring DEGREE  (size of each block)

   ML-KEM (FIPS 203): n = 256 FIXED, q = 3329, security level chosen by k:
       ML-KEM-512   k = 2   ->  d = 512
       ML-KEM-768   k = 3   ->  d = 768
       ML-KEM-1024  k = 4   ->  d = 1024
```

A *generic* attack (experiment 03) only sees `d = n·k`. A *structured* attack can exploit the ring structure inside each `n × n` block, and its cost depends on `n` and `k` separately.

---

## The experiments (real outputs)

### 01. Correctness: noise must be small compared with `q`

Each set runs 1000 encrypt/decrypt trials (fresh key every 100 messages). Decryption sees `m·⌊q/2⌉ + (eᵀr + e₂ − sᵀe₁)`. A bit flips when that noise exceeds `q/4`.

```
set                 n  k     q eta | bit err rate msg fail rate  time
tiny                8  2    97   1 |      0.00000         0.000   0.2s
small              16  2   257   1 |      0.00000         0.000   0.2s
medium             64  3   769   2 |      0.00000         0.000   0.4s
ML-KEM-512-ish    256  2  3329   3 |      0.00000         0.000   0.7s
attack-tuned        8  2    37   2 |      0.10650         0.551   0.2s
too noisy          64  2    97   2 |      0.12997         0.999   0.3s
```

The last two rows show the basic tension in lattice crypto. The noise has to be **large relative to `q`** to resist attacks (see 03), and **small relative to `q`** for decryption to work. Note that `attack-tuned` is exactly the "hard" setting used in experiments 03 and 06 — it resists the attack precisely because it is too noisy to decrypt reliably (55% of messages fail). Real schemes escape this bind by making `n·k` large: security grows with dimension much faster than the decryption noise does.

### 02. Noise is what makes LWE hard

The same `A` and `s` (n=8, k=2, so 16 unknowns, q=97), once with `e = 0` and once with `e ← {-1,0,1}`:

```
  true secret s                  0   0   0   0   0   1   1   0   0   1   1   0  -1   0   0   1

--- eta = 0 (no noise) ---
  Gaussian elimination gives     0   0   0   0   0   1   1   0   0   1   1   0  -1   0   0   1
  recovered == s ? True   small? True   (1.22 ms)

--- eta = 1 (noise in {-1,0,1}) ---
  noise e                        1   1   1   0   1  -1   0   1  -1   1   0   0   0   0   0   1
  Gaussian elimination gives    43 -41 -14  -8 -19  23  27 -21 -47 -41  13 -33  38  -1   3 -19
  recovered == s ? False   small? False   (1.18 ms)
  max |A^-1 e| = 47  (out of a possible 48): the tiny noise was amplified to near-uniform
```

With noise, elimination returns `A⁻¹b = s + A⁻¹e`. Multiplying by `A⁻¹` turns an error of size ±1 into values of size up to 47, so the answer is garbage.

### 03. The classical primal attack: cost follows `d = n·k`

**The attack.** Expand the module instance into plain LWE (`expand.py`), then build the Kannan/Bai–Galbraith embedding lattice, of dimension `2d+1`:

```
        [  q·I_d    0     0 ]       integer combination  w·[row block 1] + sᵀ·[row block 2] + 1·[last row]
    B = [ -A_bigᵀ   I_d   0 ]       = ( b − A s + q w ,  s ,  1 )  =  ( e , s , 1 )
        [   bᵀ      0     1 ]
```

`(e, s, 1)` has entries of size at most η, while a "typical" short vector of this lattice is about as long as the Gaussian heuristic `GH ≈ sqrt(D/2πe)·q^(d/D)`. The **gap** column below is `GH / ‖(e,s,1)‖`. Then run LLL, look for a row ending in ±1, read off `s`, and check that both `s` and `b − A s` are small.

Two settings, with dims `d ∈ {4,…,24}`, splits `k ∈ {1,2,4}`, 3 trials each, and a 20 s timeout (never hit):

- **easy, q=97, η=1**: gap ≈ 2.5–3.2. LLL always wins, which isolates the *cost*.
- **hard, q=37, η=2**: gap ≈ 1.2–1.4. LLL's approximation factor grows like ~1.02^(2d+1), so at some `d` it is no longer good enough and *success* collapses.

![attack time vs dimension](plots/attack_time_vs_dim.png)

![split comparison](plots/split_comparison.png)

Key observations:

1. **Time depends on `d = n·k`, not on the split.** For each `d`, the bars for `(n=d,k=1)`, `(n=d/2,k=2)` and `(n=d/4,k=4)` are within noise of each other. The generic attack is blind to the structure.
2. **LLL time is polynomial**: roughly 150× slower for 6× the dimension, i.e. about d³. What blows up is the **quality** needed. In the hard setting, LLL succeeds 100% up to d=20 and drops to 2/9 at d=24. Real attacks replace LLL by BKZ with block size β, which costs about 2^(0.29β), and the β needed grows linearly with `d`. That is where the exponential cost of ML-KEM attacks comes from: at d=512…1024, β is in the hundreds. **Experiment 06 builds that BKZ and measures the trade directly.**

### 04. Ring structure gives free samples

For one Ring-LWE sample `(a, b = a·s + e)`, multiplying by `xⁱ` gives `xⁱb = (xⁱa)·s + xⁱe`. That is a new valid sample for the **same** `s`, and its noise `xⁱe` is just `e` rotated with some signs flipped:

```
One Ring-LWE sample in Z_97[x]/(x^8+1):  a=[-27  -6 -12 -48  -6  -3  -3   7]
                                      e=[  0  -1  -1   0   0   1   1  -1]  (secret noise)

 i | x^i * e (noise of the new sample)        | valid? same size?
 0 | [  0  -1  -1   0   0   1   1  -1] | True True
 1 | [  1   0  -1  -1   0   0   1   1] | True True
 2 | [ -1   1   0  -1  -1   0   0   1] | True True
 3 | [ -1  -1   1   0  -1  -1   0   0] | True True
 4 | [  0  -1  -1   1   0  -1  -1   0] | True True
 5 | [  0   0  -1  -1   1   0  -1  -1] | True True
 6 | [  1   0   0  -1  -1   1   0  -1] | True True
 7 | [  1   1   0   0  -1  -1   1   0] | True True

All 8 rotated samples valid with equally small noise: True
Rank of the 8 rotated 'a' vectors: 8  (ONE sample -> a full 8x8 linear system)
Rows x^i*a == columns of expand.rot(a)? True
```

Plain LWE has no such map: two samples are related only by sharing `s`. In the ring, the multiplicative action of `x`, along with units, ideals, Galois automorphisms `x ↦ xʲ` and subfields, is extra algebra that *only structured attacks* can exploit. In Module-LWE that algebra lives inside each ring element. The `k × k` arrangement on top of it is unstructured.

### 05. Growth curves and "galactic" algorithms

![growth](plots/growth.png)

```
log2(cost) at selected n:
     n          n^3      n^(log2    2^sqrt(n)          2^n
    16         12.0         16.0          4.0         16.0
    64         18.0         36.0          8.0         64.0
   256         24.0         64.0         16.0        256.0
  1024         30.0        100.0         32.0       1024.0
  4096         36.0        144.0         64.0       4096.0

Note: the quasi-polynomial n^(log2 n) is WORSE than 2^sqrt(n) for every 16 < n < 65536;
it only wins for n > 2^16 = 65536.
```

"Quasi-polynomial" (`n^O(log n)`) is asymptotically far better than exponential, but it is not polynomial, and at realistic sizes the constants decide. The dashed curve, `2^200 · n^(log₂n)`, is a made-up illustration of a hidden constant. An algorithm like that is asymptotically faster than `2^n`, yet costs more than `2^128` everywhere on the chart. An algorithm in that situation is called **galactic**: it only wins on inputs larger than anything anyone will ever use.

### 06. Block size: what it buys, and what it costs

`mlwe/lll.py` also implements **BKZ-β** (Schnorr–Euchner). LLL only ever compares two consecutive basis vectors, which fixes its quality at roughly 1.02^D. BKZ instead takes every window of β consecutive vectors, projects it orthogonally to everything before it, and finds that block's **exact** shortest vector by depth-first enumeration. β is the dial: β=2 is plain LLL, β=D is exact SVP for the whole lattice.

Same hard setting as experiment 03 (q=37, η=2, k=1), 3 trials each:

```
  d  dim           method   success  mean time
 20   41     LLL (beta=2)      3/3      0.22s
 20   41            BKZ-8      3/3      0.93s
 20   41           BKZ-16      3/3      1.62s
 20   41  LLL x5 restarts      3/3      0.22s

 24   49     LLL (beta=2)      1/3      0.32s
 24   49            BKZ-8      3/3      1.75s
 24   49           BKZ-16      3/3      3.06s
 24   49  LLL x5 restarts      3/3      0.79s

 28   57     LLL (beta=2)      0/3      0.45s
 28   57            BKZ-8      3/3      2.91s
 28   57           BKZ-16      3/3      4.46s
 28   57  LLL x5 restarts      3/3      1.51s
```

![block size](plots/block_size.png)

**Block size buys reach.** Plain LLL collapses — 1/3 at d=24, 0/3 at d=28 — while BKZ-8 and BKZ-16 still solve every instance. And it is not free: BKZ-8's mean time climbs 0.93s → 1.75s → 2.91s over the same range, where LLL stays cheap and simply fails.

> **⚠️ Honest caveat, which is why the control is in the plot.**
> BKZ is not purely "LLL plus enumeration" — after each insertion it also re-runs LLL on the prefix, and that churn helps on its own. So the experiment also runs a deliberately cheap control: **plain LLL restarted 5 times from randomly permuted bases**, with no enumeration at all. The control matches BKZ at every dimension here (3/3 throughout) and costs *less*.
>
> **So these numbers do not show enumeration beating restarts.** They show BKZ beating *single-shot* LLL. At toy dimensions the planted vector is findable by luck, so cheap randomization competes well; block size only earns its keep once instances are genuinely hard. Measured separately at d=32 (left out of the run for time): LLL 0/3, restarts 0/3, BKZ-8 0/3, BKZ-16 0/3 — everything fails. Pushing to β=24 recovered 1/3, at **39s** per instance against 8s for β=16.
>
> That last ratio is the real lesson. You can always win by raising β, and the bill grows far faster than the success rate — about 2^(0.29β) in good implementations. ML-KEM sits at d=512 and up, where the required β is in the hundreds.

---

## Summary table: measured primal-attack times

Mean seconds over 3 trials, and successes out of 9 (three `k` splits × 3 trials), from the 91 s run above:

| d = n·k | lattice dim | easy q=97 η=1: k=1 / k=2 / k=4 | success | hard q=37 η=2: k=1 / k=2 / k=4 | success |
|---:|---:|---|---|---|---|
|  4 |  9 | 0.003 / 0.003 / 0.003 s | 9/9 | 0.003 / 0.003 / 0.002 s | 9/9 |
|  8 | 17 | 0.020 / 0.021 / 0.017 s | 9/9 | 0.016 / 0.017 / 0.017 s | 9/9 |
| 12 | 25 | 0.061 / 0.056 / 0.061 s | 9/9 | 0.053 / 0.048 / 0.047 s | 9/9 |
| 16 | 33 | 0.140 / 0.149 / 0.145 s | 9/9 | 0.131 / 0.124 / 0.115 s | 9/9 |
| 20 | 41 | 0.270 / 0.264 / 0.289 s | 9/9 | 0.222 / 0.212 / 0.199 s | 9/9 |
| 24 | 49 | 0.458 / 0.440 / 0.443 s | 9/9 | 0.331 / 0.320 / 0.321 s | **2/9** |

And with BKZ, at the hard setting with k=1 (3 trials each):

| d | LLL (β=2) | BKZ-8 | BKZ-16 | LLL ×5 restarts |
|---:|---|---|---|---|
| 20 | 3/3, 0.22 s | 3/3, 0.93 s | 3/3, 1.62 s | 3/3, 0.22 s |
| 24 | 1/3, 0.32 s | 3/3, 1.75 s | 3/3, 3.06 s | 3/3, 0.79 s |
| 28 | 0/3, 0.45 s | 3/3, 2.91 s | 3/3, 4.46 s | 3/3, 1.51 s |
| 32 (measured separately) | 0/3 | 0/3 | 0/3 | 0/3 |

For scale, ML-KEM-512 has `d = 512`. That is a lattice of dimension around 1000 that needs BKZ with block size in the hundreds, far beyond anything here.

---

## How this connects to Anthropic's Nov 30 2026 lattice papers

What follows is a summary of the public statements, not of the papers themselves. Read the sources:
[CIRG statement](https://cirg.org/statements/1/) · [Scott Aaronson, "Now It Can Be Told"](https://scottaaronson.blog/?p=10405).

- **What was claimed.** A *quantum*, quasi-polynomial-time algorithm for certain structured module-lattice problems, including some Ring-LWE / Module-LWE variants, over power-of-two cyclotomic rings. Per the CIRG statement, the running time is about `n^poly(k) · log n` for rank-`k` modules of degree `n`. For **fixed `k`** that is quasi-polynomial in `n` (`n^O(log n)`, the blue curve in experiment 05), and it is **exponential in poly(k)**. CIRG reports no improvement in *classical* attacks on mainstream schemes, and no quantum speedup for *unstructured* lattices.
- **Why it is "galactic" for ML-KEM.** The speedup is asymptotic in the ring degree `n`. ML-KEM **fixes `n = 256`** and raises security by increasing `k` (2/3/4), which is exactly the parameter the new algorithm is exponential in. At standard parameters, the statements say the attack needs vastly more computation than the best existing attacks (which are already infeasible), plus a large-scale quantum computer. Experiment 05 shows how that can happen: a quasi-polynomial curve with large constants never drops below the security line in the range that matters.
- **Why scaling `k` and not `n` matters.** Experiment 04 shows that the algebraic handles (free rotations, units, automorphisms) live *inside* each degree-`n` ring element. Increasing `k` adds unstructured module dimensions those handles do not reach directly. Increasing `n` would instead give a structured attack *more* of what it exploits. Experiment 03 shows the other side: for *generic* attacks only `n·k` matters, so ML-KEM's choice costs nothing against classical attacks.
- **Lean 4 verification.** The results are sometimes described as having been checked in the Lean 4 proof assistant. Neither linked page establishes that: the CIRG statement does not mention Lean, and Aaronson's post does not describe a Lean verification of this result, though a commenter links a Lean 4 formalization repository. Check the papers themselves for what was formally verified. In general, a machine-checked proof guarantees the *mathematical statements* (for example, correctness of a reduction). It does not guarantee concrete running time on real hardware.
- **Practical takeaway (per CIRG).** Continue the post-quantum migration, prefer the highest security level an application can afford, use hybrids and crypto-agile designs, and standardize diverse alternatives.

This lab implements **none** of the quantum algorithm. It is a classical sandbox for building intuition about the parameters `n`, `k`, `q` and η that the papers talk about.

---

## Tour of the code (what to read first)

- `poly.mul`: negacyclic product. Ordinary convolution, then the high half is **subtracted** from the low half, because `x^(n+t) = −x^t`. `poly.mul_loop` is the same thing as an explicit double loop.
- `expand.rot(a)`: column `j` is `a·xʲ`. Each column is the previous one shifted down, with the wrapped entry negated. `expand_matrix` tiles `k×k` of these blocks.
- `attack.embedding_basis`: the `(2d+1)`-dimensional basis above. `primal_embedding_attack` reduces it and searches for `(e, s, 1)`.
- `lll.lll`: size-reduce `b_k` by `round(mu[k,j])·b_j`, test the Lovász condition, swap and update `mu`/`Bs_norm` in O(D), and step back.
- `lll.bkz`: tours over every block start `k`, enumerates the projected block `k..k+β-1`, and inserts anything strictly shorter than the current `b*_k`.
- `lll._enumerate_block`: depth-first search over coefficient vectors. Fix `x_{m-1}` first; once the higher coordinates are chosen, `c_a` is minimised at `x_a ≈ center_a`, so try `round(center_a)` and step outward, pruning a direction the moment its cost passes the best found. Checked against brute force in the tests.
- `lll.insert_combination`: makes row `k` equal `Σ x_a·b_{k+a}` using 2×2 extended-gcd moves, so the lattice is preserved exactly. Works because an enumerated shortest vector always has primitive coefficients.
