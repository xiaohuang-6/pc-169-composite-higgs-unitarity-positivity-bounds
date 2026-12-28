# PC-169: Exact CCWZ Unitarity, Dispersion Positivity Cones, Multi-Coset 2026 Bounds, and Flavor/EDM Exclusion Wedges for Composite Higgs Models

**Problem:** Physics Commons **PC-169** (`PC-000169`) — *"Is the 125 GeV Higgs boson elementary or composite?"*
**Scope:** Strictly a **partial result**. Whether the observed 125 GeV Higgs boson is elementary or composite remains experimentally and theoretically open. This repository delivers exact algebraic, dispersive, statistical, and parameter-space constraints characterizing the composite-Higgs hypothesis using 2026 LHC/PDG data and future-collider forecasts, while maintaining 100% disjointness from `PC-1992` (`#11109`, which covered basic `MCHM4`/`MCHM5` fine-tuning and Gfitter 2018 `(S, T, kappa_V)` bounds).

## Contents

| Path | Description |
| --- | --- |
| `proof.md` | Full derivations, exact theorems, primary-source audit, tables, and honest limitations |
| `log.md` | Chronological workflow log including caught bugs and fixes |
| `verify.sh` | Reproducible entrypoint (`python3 -O` and `PYTHONOPTIMIZE` refused) |
| `manifest.json` | SHA-256 integrity manifest (`pc-manifest/1`) covering all tracked repo files |
| `trace/events.jsonl` | Redacted machine-readable provenance trace (`pc-trace/1`) |
| `scripts/common_pc169.py` | Shared 80-dps `python-flint` Arb (with `mpmath.iv` fallback) & deterministic JSON helpers |
| `scripts/prove_theorem_1.py` | Theorem 1: CCWZ geometry, `SO(5)/SO(4)`, `SO(6)/SO(5)`, `SU(4)/Sp(4)` isomorphism, coupled-channel `V_L V_L / hh` unitarity, LRV sum rules, SILH dictionary |
| `scripts/prove_theorem_2.py` | Theorem 2: Exact `S_3` crossing algebra, FRU/LRV dispersion weights, 2D EWChL & 3D SMEFT dim-8 positivity cones, HEFT-hedron embedding, finite-cutoff capping |
| `scripts/prove_theorem_3.py` | Theorem 3: Multi-coset (`MCHM4`, `MCHM5`, `MCHM10`, `MCHM14`, `SO(6)/SO(5)`, `SU(4)/Sp(4)`) 2026 joint profile-likelihood bounds & Fisher future-collider reach |
| `scripts/prove_theorem_4.py` | Theorem 4: CMS Run 2+3 `(W, Y)` audit, 80-dps rescaled 2026 flavor/EDM bounds, and `(g_*, f)` exclusion wedge (anarchic vs MFV/U(3) vs emergent IR) |
| `scripts/audit_literature.py` | Dynamic primary-source audit (`checked_by_calculation` vs `manual_reading_only`, zero hardcoded booleans) |
| `scripts/crosscheck.cpp` | Independent zero-warning ISO C++17 (`-std=c++17 -O3 -Wall -Wextra -Werror`) cross-check |
| `scripts/check_all.py` | Orchestrator verifying `manifest.json`, C++17 agreement, and `26/26` math + adversarial tamper tests |
| `data/results_t{1,2,3,4}.json` | Deterministic canonical JSON outputs |
| `data/audit_report.json` | Deterministic literature-audit JSON output |

## Key Verified Results

1. **Theorem 1 — CCWZ Geometry, Coset Isomorphism & Coupled-Channel Unitarity:**
   Explicit Lie-algebra construction verifies the symmetric-space grading and constant positive curvature $K = 1/f^2$ of $SO(4)/SO(3)$, $SO(5)/SO(4)$, and $SO(6)/SO(5)$, plus the Pfaffian isomorphism $SU(4)/Sp(4) \cong SO(6)/SO(5)$ (matching exact `1402.0233v3` Eq. (26) normalization $f_{\rm CS} = 2\sqrt{2}\, f_{1402}$). Coupled-channel $I=0, J=0$ $O(s)$ eigenvalues are $\{-1/2, +3/2\}$ on $S^4$ and $\{-1/2, -1/2, +2\}$ on $S^5$, lowering the unitarity scale below single-channel $V_L V_L$ to $\Lambda_U^{SO(5)} = \sqrt{16\pi/3}\, f$ and $\Lambda_U^{SO(6)} = \sqrt{4\pi}\, f$.
2. **Theorem 2 — Crossing Algebra & Exact Positivity Cones:**
   Exact $S_3$ crossing algebra yields the Falkowski–Rychkov–Urbano (`arXiv:1202.1532v3` Eq. (2)) weights $(2, 3, -5)/6$ and proves $\kappa_V > 1$ requires an $I=2$ UV state. Exact Wick contraction yields the 2D EWChL cone $\alpha_4 \ge 0,\ \alpha_4 + \alpha_5 \ge 0$ (plane fraction $3/8$) and the 3D SMEFT dim-8 $D^4 H^4$ cone matching Remmen–Rodd (`arXiv:1908.09845v3` Eqs. (48)–(50)), with exact solid angle $\Omega = 5\pi/4$ (sphere fraction $5/16$, strictly $5/6$ of the 2D custodial cone). Including both direct and crossed vector poles gives $\alpha_4 = -\alpha_5 = \xi v^2/(4 m_\rho^2) = 8.420\times 10^{-5}$ at $\xi=0.05,\ m_\rho=3\text{ TeV}$, with an illustrative $\Gamma/m=0.5$ comparison supported by a $\beta^3$ running-width Breit–Wigner integral.
3. **Theorem 3 — 2026 Multi-Coset Sensitivities & Fisher Forecasts:**
   Combines ATLAS Run 2 simultaneous $(\kappa_V, \kappa_F)$ (`arXiv:2608.07332v1`, Fig. 6, $\rho = +0.40$; standalone Table 5 $|\kappa_g|=0.99\pm 0.07$ for `MCHM14`), PDG 2026 Table 10.8 $(S, T, U)$, and (as **illustrative sensitivities**, since `arXiv:2602.23991v3` Figs. 3–4 fix all other $\kappa$ to SM) ATLAS+CMS Run 2 $HH$ (`0.73 < \kappa_{2V} < 1.3$, `-0.71 < \kappa_\lambda < 6.1`). Quantifies the factor-of-2 VBF high-energy amplitude shift ($\kappa_V^2 - \kappa_{2V} = \xi$ vs $1 - \kappa_{2V} = 2\xi$) and presents diagonal future-collider Fisher forecasts (`arXiv:1905.03764v3` Table 3 + `arXiv:2211.11084v3` Table 1-4) as illustrative sensitivities (using $\kappa_g$-only for `MCHM14`).
4. **Theorem 4 — CMS 2026 `(W, Y)` Audit & `(g_*, f)` Exclusion Wedge:**
   Audits CMS Run 2+3 `EXO-25-001` (`arXiv:2610.04782v1`, $207\text{ fb}^{-1}$) Eqs. (2), (4)–(5), Tables 2–3, and Figs. 6–7; rescales `arXiv:1205.5803v2` Table 1 to JILA 2023 $d_e$ (`arXiv:2212.11841v3`), MEG II 2025 $\mu\to e\gamma$ (`arXiv:2504.15711`), and PSI 2020 $d_n$ (`arXiv:2001.11966v1`); and recomputes `arXiv:2507.05332v1` Appendix C (`C2`–`C5`, including dijet bounds and $m_*\ge 6.6\text{ TeV}/(g_*\epsilon_t^2)$) with explicit mixing and custodial assumptions against the standalone single-H `MCHM5` cut ($f > 0.894\text{ TeV}$), using **Holographic composite Higgs** (`10.1 TeV`) as primary CMS $(W, Y)$ bound (`CMS = S_UV` at $g_* = 2.45$) alongside custodial Little Higgs (`7.2 TeV`, $g_* = 1.75$) for comparison. With HCH `10.1 TeV`, log-box survival fractions are `48.65%` (universal-only and partial RH univ. custodial; vs `51.29%` w/ CLH), `41.60%` [`45.49%`] (MFV custodial `C2+C5`), `38.66%` [`43.33%`] (partial non-custodial `C4`), `28.29%` [`36.11%`] (MFV non-custodial `C2+C4`), and `0.00%` (anarchic PC, $f > 175.76\text{ TeV}$).

## Reproducibility

```bash
./verify.sh
# Full deterministic recomputation check (requires Python 3.13+, sympy, numpy, mpmath, python-flint optional, g++ C++17):
python3 -B scripts/check_all.py --recompute --skip-manifest
```

`python3 -O -B scripts/check_all.py` and `PYTHONOPTIMIZE=1 ./verify.sh` are strictly refused (exit code `2` / `1`).

## License

Text and data are licensed under CC BY 4.0. Code in `scripts/` and `verify.sh` is licensed under Apache-2.0. See `LICENSE`. No PDFs, `.tex` sources, or third-party data files are redistributed.
