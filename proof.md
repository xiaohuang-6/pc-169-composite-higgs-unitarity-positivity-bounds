# PC-169 Proof & Technical Report

**Problem:** PC-169 (`PC-000169`) — *Is the 125 GeV Higgs boson elementary or composite?*
**Status:** Strictly a **partial result** (does not resolve whether the observed 125 GeV Higgs boson is elementary or composite in nature).
**Disjointness from `PC-1992` (`#11109`):** `PC-1992` addressed the dynamical origin of EWSB, covering basic `MCHM4`/`MCHM5` fine-tuning and Gfitter 2018 ($U=0$) $(S, T, \kappa_V, \kappa_f)$ bounds. This work is strictly disjoint: it constructs exact CCWZ multi-coset geometries and coupled-channel $V_L V_L / hh$ unitarity sum rules, exact $S_3$ crossing algebra and 2D/3D/5D dispersion positivity cones, 2026 multi-coset sensitivities across six cosets/representations (separating standalone simultaneous $(\kappa_V,\kappa_F)$ and PDG 2026 $(S,T,U)$ bounds from illustrative fixed-other-$\kappa$ $HH$ sensitivities), illustrative diagonal future-collider Fisher forecasts, and the partial-compositeness $(g_*, f)$ exclusion wedge combining CMS Run 2+3 $(W, Y)$ dilepton bounds with 2023–2025 EDM/LFV updates and `arXiv:2507.05332v1` Appendix C flavor/dijet constraints.

---

## 1. Theorem 1: Exact CCWZ Geometry, Coset Isomorphism, and Coupled-Channel Unitarity

### 1.1 Symmetric-Space Construction and Curvature
In `scripts/prove_theorem_1.py`, we construct explicit Hermitian generators normalized to $\mathrm{Tr}(T^A T^B) = 2\delta^{AB}$ for $SO(4)/SO(3)$, $SO(5)/SO(4)$, and $SO(6)/SO(5)$, verify the symmetric-space grading $[H, H] \subset H$, $[H, K] \subset K$, $[K, K] \subset H$, evaluate $\Sigma = \exp(i\theta T_{0, n-1})\Sigma_0$, and compute the induced Riemann curvature tensor on the totally geodesic 2-sphere slice:

$$K = \frac{R_{0101}}{g_{00} g_{11} - g_{01}^2} = \frac{1}{f^2}, \qquad R = \frac{(n-1)(n-2)}{f^2},$$

yielding $R = 6/f^2$ ($SO(4)/SO(3)$), $12/f^2$ ($SO(5)/SO(4)$), and $20/f^2$ ($SO(6)/SO(5)$). Expanding the gauge-boson kinetic term $\propto f^2 \sin^2(\theta_0 + \chi/f)$ around $v = f\sin\theta_0$ ($\xi \equiv \sin^2\theta_0 = v^2/f^2$) gives exactly:

$$a \equiv \kappa_V = \cos\theta_0 = \sqrt{1 - \xi}, \qquad b \equiv \kappa_{2V} = \cos(2\theta_0) = 1 - 2\xi, \qquad b - a^2 = -\xi.$$

### 1.2 Explicit $SU(4)/Sp(4) \cong SO(6)/SO(5)$ Isomorphism and Normalization
Using the antisymmetric symplectic form $\Sigma_0 = \mathrm{diag}(i\sigma_2, i\sigma_2)$ (with $\Sigma_0^T = -\Sigma_0$, $\Sigma_0^2 = -I_4$), we decompose the 15 traceless Hermitian generators of $\mathfrak{su}(4)$ into 10 unbroken generators of $\mathfrak{sp}(4)$ ($T\Sigma_0 + \Sigma_0 T^T = 0$) and 5 broken generators ($X\Sigma_0 - \Sigma_0 X^T = 0$). Constructing an orthonormal basis $\{E_0, \dots, E_5\}$ of antisymmetric $4\times 4$ matrices with respect to the Pfaffian symmetric bilinear form yields metric $I_6$, maps all 10 $\mathfrak{sp}(4)$ generators into $\mathfrak{so}(5)$ (annihilating $E_0 = -\Sigma_0/\sqrt{2}$), and maps all 5 broken generators into the $SO(6)/SO(5)$ coset with $\mathrm{Tr}(R^a R^b) = 4\delta^{ab}$.

Evaluating $\mathcal{L} = \frac{f_{\rm CS}^2}{8}\mathrm{Tr}[(D_\mu\Sigma)^\dagger D^\mu\Sigma]$ with $\Sigma = \exp(i\sqrt{2}\, h X_h / f_{\rm CS})\Sigma_0$ and $\mathrm{Tr}(X_h^2) = 1/2$ yields kinetic coefficient $\frac{1}{8}(\partial h)^2$ and $W^3$ mass term $\frac{1}{8} g^2 f_{\rm CS}^2 \sin^2\!\bigl(h/(2 f_{\rm CS})\bigr)$. Setting canonical $h_c = h/2$ yields $\frac{1}{2}(\partial h_c)^2$ and $v = f_{\rm CS}\sin(\langle h_c\rangle / f_{\rm CS})$; matching `arXiv:1402.0233v3` Eq. (26) ($v = 2\sqrt{2}\, f_{1402}\sin\theta$) fixes $f_{\rm CS} = 2\sqrt{2}\, f_{1402}$.

### 1.3 Coupled-Channel $V_L V_L / hh$ Partial-Wave Unitarity
In the Goldstone equivalence limit ($s \gg m_h^2, m_W^2$), for general $(a, b, c_3, c_4)$, the tree-level amplitudes obey:

$$A_{VV}(s) = \frac{1 - a^2}{v^2} s - \frac{a^2 m_h^2}{v^2} + \mathcal{O}(s^{-1}), \qquad M_{VV\to hh}(s) = \frac{a^2 - b}{v^2} s + \frac{a m_h^2(2a - 3 c_3)}{v^2} + \mathcal{O}(s^{-1}),$$

$$M_{4h}(s) = -\frac{3 c_4 m_h^2}{v^2} + \mathcal{O}(s^{-1}).$$

In the orthonormal custodial-singlet basis $\bigl\{|I=0, VV\rangle = (\sqrt{2}|W^+W^-\rangle + |ZZ\rangle/\sqrt{2})/\sqrt{3},\ |hh\rangle/\sqrt{2}\bigr\}$, the $O(s)$ matrix in $a_0^{I=0}(s) = \frac{1}{16\pi} T_0^{I=0}(s)$ is:

$$T_0^{(s)} = \frac{s}{v^2}\begin{pmatrix} 1 - a^2 & \frac{\sqrt{3}}{2}(a^2 - b) \\ \frac{\sqrt{3}}{2}(a^2 - b) & 0 \end{pmatrix},$$

whose eigenvalues are $\lambda_\pm = \frac{1}{2}\bigl[(1 - a^2) \pm \sqrt{(1 - a^2)^2 + 3(a^2 - b)^2}\bigr]$. In the SM limit ($a=b=c_3=c_4=1$), $T_0^{(s)} = 0$ and the $O(s^0)$ eigenvalues are $\{-3 m_h^2/v^2, -m_h^2/v^2\}$, reproducing the Lee–Quigg–Thacker bound $m_h \le \sqrt{8\pi/3}\, v = 712.65939284615\text{ GeV}$ (80-dps Arb certification, `rad = 3.41e-78`). On $SO(5)/SO(4)$ ($a^2 - b = \xi = 1 - a^2$), the eigenvalues are $\{-1/2, +3/2\}\, s/f^2$ (reflecting the $SO(4)$ decomposition $\mathbf{1} \oplus \mathbf{9}$ of $S^4$). On $SO(6)/SO(5)$ (adding $|\eta\eta\rangle/\sqrt{2}$), the $3\times 3$ eigenvalues are $\{-1/2, -1/2, +2\}\, s/f^2$.

Imposing $|\mathrm{Re}\, a_0^{\max}(\Lambda_U^2)| \le 1/2$ gives the strict hierarchy $\Lambda_U^{SO(6)} = \sqrt{4\pi}\, f < \Lambda_U^{SO(5)} = \sqrt{16\pi/3}\, f < \Lambda_U^{VV, I=0} = \sqrt{8\pi}\, f < \Lambda_U^{VV, I=2} = \sqrt{16\pi}\, f < \Lambda_{\rm NDA} = 4\pi f$:

| $\xi$ | $f$ [TeV] | $\Lambda_U^{SO(6)}$ [TeV] | $\Lambda_U^{SO(5)}$ [TeV] | $\Lambda_U^{VV,I=0}$ [TeV] | $\Lambda_U^{VV,I=2}$ [TeV] | $4\pi f$ [TeV] |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 2.462 | 8.728 | 10.079 | 12.344 | 17.457 | 30.941 |
| 0.02 | 1.741 | 6.172 | 7.127 | 8.728 | 12.344 | 21.879 |
| 0.05 | 1.101 | 3.903 | 4.507 | 5.520 | 7.807 | 13.837 |
| 0.10 | 0.779 | 2.760 | 3.187 | 3.903 | 5.520 | 9.784 |
| 1.00 | 0.246 | 0.873 | 1.008 | 1.234 | 1.746 | 3.094 |

For single narrow resonances entering the forward difference $M_{+-}(s,0) - M_{++}(s,0)$, the dispersion residue gives $\Delta(1 - a^2) = +g_\sigma^2$ (singlet scalar), $+g_\rho^2 v^2/m_\rho^2$ (vector triplet), and $-g_2^2$ (doubly-charged $I=2$ scalar $\phi_2$), proving algebraically that $a > 1$ ($\kappa_V > 1$) requires an $I=2$ resonance.

### 1.4 SILH Basis Dictionary
SymPy series inversion of the canonical Higgs field for $\mathcal{L}_{\rm SILH} \supset \frac{c_H}{2 f^2}(\partial_\mu|H|^2)^2 - \frac{c_6 \lambda}{f^2}|H|^6$ (`arXiv:hep-ph/0703164v2`) reproduces:

$$a = 1 - \frac{c_H}{2}\xi + \mathcal{O}(\xi^2), \qquad b = 1 - 2 c_H \xi + \mathcal{O}(\xi^2), \qquad b - a^2 = -c_H \xi, \qquad c_3 = 1 + \left(c_6 - \frac{3}{2} c_H\right)\xi,$$

matching $SO(5)/SO(4)$ and $SO(6)/SO(5)$ (unmixed) at $c_H = 1, c_6 = 0$.

---

## 2. Theorem 2: Exact Crossing Algebra, Dispersion Sum Rules, and Positivity Cones

### 2.1 $S_3$ Isospin Crossing Algebra and LRV/FRU Sum Rule
In `scripts/prove_theorem_2.py`, we construct the exact $3\times 3$ custodial-isospin ($I=0,1,2$) crossing matrices $C_{st}, C_{su}, C_{tu}$ and verify $C_{st}^2 = C_{su}^2 = C_{tu}^2 = I_3$, $(C_{st} C_{su})^3 = I_3$, and $C_{st} C_{su} C_{st} = C_{tu}$. The forward difference $v_{\rm LRV} = v_{+-} - v_{++} = (1/3,\ 1/2,\ -5/6)^T$ is an exact $-1$ eigenvector of $C_{su}$, yielding:

$$1 - a^2 = \frac{v^2}{6\pi}\int_0^\infty \frac{ds}{s}\bigl(2\sigma_{I=0}^{\rm tot}(s) + 3\sigma_{I=1}^{\rm tot}(s) - 5\sigma_{I=2}^{\rm tot}(s)\bigr),$$

matching `arXiv:1202.1532v3` Eq. (2) and `arXiv:0907.5413v2` Eq. (45) identically.

### 2.2 Exact 2D EWChL $(\alpha_4, \alpha_5)$ and 5D $(V_L, h)$ Positivity Cones
From exact 24-permutation Wick contraction of $\mathcal{L}_4 = \alpha_4 [\mathrm{Tr}(V_\mu V_\nu)]^2$ and $\mathcal{L}_5 = \alpha_5 [\mathrm{Tr}(V_\mu V^\mu)]^2$, we obtain $A^{(4)}(s,t,u) = \frac{4}{v^4}[\alpha_4(t^2+u^2) + 2\alpha_5 s^2]$. Forward positivity in $W^+Z\to W^+Z$ ($\alpha_4$), $ZZ\to ZZ$ ($2(\alpha_4+\alpha_5)$), and $W^+W^\pm\to W^+W^\pm$ ($\frac{3}{2}\alpha_4+\alpha_5$) yields the minimal tight cone:

$$\alpha_4 \ge 0, \qquad \alpha_4 + \alpha_5 \ge 0,$$

spanning angle $3\pi/4$ (exact plane fraction $3/8 = 0.375$). All unitary tree-level UV rays lie inside it: scalar singlet $(0,1)$, vector triplet $(1,-1)$, doubly-charged $I=2$ scalar $(1,-1/3)$, and spin-2 singlet $(1,-1/4)$. Including $V_L h$ and $hh$ $O(s^2)$ couplings $(c_1, c_2, c_{hh})$ with $A_Z \equiv \alpha_4+\alpha_5$ yields exact elastic/superposed bounds $A_Z \ge 0$, $c_1 \ge 0$, $c_{hh} \ge 0$, $c_2 \le \sqrt{A_Z c_{hh}}$, and $c_1 + c_2 \ge -\sqrt{A_Z c_{hh}}$ (verified with exact $SO(2)$-invariant point $M = 1 + \cos^2(\theta - \phi)$).

### 2.3 Exact 3D SMEFT Dim-8 $D^4 H^4$ Cone, Embedding, and Single-$\rho$ Finite-Cutoff Cap
Expanding the three Hermitian operators $O_1^{H4} = (D_\mu H^\dagger D_\nu H)(D^\nu H^\dagger D^\mu H)$, $O_2^{H4} = (D_\mu H^\dagger D_\nu H)(D^\mu H^\dagger D^\nu H)$, and $O_3^{H4} = (D_\mu H^\dagger D^\mu H)(D_\nu H^\dagger D^\nu H)$ (`arXiv:1908.09845v3` Eq. (47)) via $S_{\mu\nu} = \partial_\mu\phi\cdot\partial_\nu\phi$ and $A_{\mu\nu} = \partial_\mu\phi\cdot J\partial_\nu\phi$ yields the exact minimal facet inequalities:

$$C_2 \ge 0, \qquad C_1 + C_2 \ge 0, \qquad C_1 + C_2 + C_3 \ge 0,$$

reproducing `arXiv:1908.09845v3` Eqs. (48)–(50) identically. The extreme rays are $(0,0,1)$, $(1,0,-1)$, and $(-1,1,0)$. By Girard's spherical excess theorem (independently cross-checked by Oosterom–Strackee in `audit_literature.py` and C++17 to $\le 10^{-12}$), the solid angle is exactly:

$$\Omega = \frac{5\pi}{4}\text{ sr}, \qquad \frac{\Omega}{4\pi} = \frac{5}{16} = 0.3125,$$

strictly $5/6$ of the 2D custodial cone ($3/8$). Custodial symmetry enforces $C_1 = C_2 = C_s$ (eliminating $A_{\mu\nu}^2$), mapping into the 2D slice $(\alpha_4 = c_1 = C_s/8,\ \alpha_5 = c_2 = C_3/16,\ c_{hh} = \alpha_4 + \alpha_5)$ of the NLO HEFT-hedron (`arXiv:2412.14155v1` Tables 1, 3, 4; note the full 15-dim non-custodial HEFT-hedron reported in `arXiv:2412.14155v1` permits ~5% of WC volume and <26% of the 5D $V_L V_L$ experimentally allowed box).

For a single custodial vector triplet $\rho_\mu^a$ ($I=1, J=1$) coupling as $\mathcal{L}_\rho = g_{\rho\pi\pi}\,\rho_\mu^a \epsilon^{abc}\pi^b\partial^\mu\pi^c$ (keeping $g_{\rho\pi\pi}$ distinct from the composite coupling $g_*$; partial width $\Gamma(\rho^0\to\pi^+\pi^-) = g_{\rho\pi\pi}^2 m_\rho/(48\pi)$), the tree-level exchange amplitude is:

$$A_\rho(s,t,u) = g_{\rho\pi\pi}^2\left[\frac{s-u}{m_\rho^2 - t} + \frac{s-t}{m_\rho^2 - u}\right] = \frac{3 g_{\rho\pi\pi}^2}{m_\rho^2}s + \frac{g_{\rho\pi\pi}^2}{m_\rho^4}\bigl[(t^2+u^2)-2s^2\bigr] + \mathcal{O}(m_\rho^{-6}),$$

verified symbolically in SymPy. Equivalently, in forward $W^+Z \to W^+Z$ scattering ($t=0, u=-s$), **both** the direct $s$-channel pole and the crossed $u$-channel pole contribute:

$$\mathcal{M}_{WZ}^\rho(s,0) = g_{\rho\pi\pi}^2\left[\frac{s}{m_\rho^2 - s} - \frac{s}{m_\rho^2 + s}\right] = \frac{2 g_{\rho\pi\pi}^2 s^2}{m_\rho^4 - s^2} = \frac{2 g_{\rho\pi\pi}^2}{m_\rho^4}s^2 + \mathcal{O}(s^4/m_\rho^8),$$

canceling at $\mathcal{O}(s)$ and adding equally ($+g_{\rho\pi\pi}^2 s^2/m_\rho^4$ each) at $\mathcal{O}(s^2)$. Matching to $A^{(4)}(s,t,u) = \frac{4}{v^4}[\alpha_4(t^2+u^2)+2\alpha_5 s^2]$ (equivalently $\mathcal{M}_{WZ}^{(4)}(s,0) = \frac{8\alpha_4}{v^4}s^2$) yields $\alpha_4 = -\alpha_5 = g_{\rho\pi\pi}^2 v^4/(4 m_\rho^4)$. Under single narrow-$\rho$ saturation of the LRV sum rule $1 - a^2 = g_{\rho\pi\pi}^2 v^2/m_\rho^2 = \xi = v^2/f^2$ (i.e., $g_{\rho\pi\pi} = m_\rho/f$):

$$\alpha_4 = -\alpha_5 = \frac{\xi v^2}{4 m_\rho^2} = \frac{\xi^2}{4 g_{\rho\pi\pi}^2}.$$

At $\xi = 0.05$ and $m_\rho = 3\text{ TeV}$ ($g_{\rho\pi\pi} = 2.724$, $\Gamma_\rho/m_\rho = 0.0492$), 80-dps Arb certifies $\alpha_4 = -\alpha_5 = 8.420016172\times 10^{-5}$. For an **illustrative** broad-resonance width comparison at $\eta \equiv \Gamma_\rho/m_\rho = 0.5$ ($g_{\rho\pi\pi}^2 = 24\pi$) and $m_\rho = 3\text{ TeV}$, the narrow-width extrapolation $12\pi\eta(v/m_\rho)^4 = 6\pi(v/m_\rho)^4 = 8.553\times 10^{-4}$ lies $10.16\times$ above the LRV-saturated value. Because $\eta = 0.5$ violates the narrow-width approximation, we also compute the elastic-unitary $P$-wave $\beta^3$ running-width Breit–Wigner dispersion integral ($\sqrt{s}\,\Gamma(s) = \eta s(1 - 4m_W^2/s)^{3/2}$, $s_{\rm th} = 4m_W^2$; narrow-width limit verified at $\eta=0.01$ to $0.999\times$ inside $[m_\rho/2, 2m_\rho]$): at $\eta = 0.5$ it yields $\alpha_4^{\rm BW} = 1.331\times 10^{-3}$ over $[4m_W^2,\infty)$ ($1.557\times$ the narrow-width extrapolation; modifying the LRV integral to $0.849\times$ its narrow-width value) and $8.144\times 10^{-4}$ over $[m_\rho/2, 2m_\rho]$ ($0.952\times$). Because the finite-width integral depends on the width ansatz (constant-width BW lacks IR threshold suppression), the $\Gamma/m = 0.5$ comparison is strictly **illustrative**.

---

## 3. Theorem 3: Multi-Coset 2026 Sensitivities & Future-Collider Fisher Forecasts

Inputs (zero double counting across independent experimental summary likelihoods):
- **Single-Higgs (`arXiv:2608.07332v1`, Fig. 6, p. 18):** $\kappa_V = 1.002^{+0.027}_{-0.026}$, $\kappa_F = 0.945^{+0.043}_{-0.041}$, $\rho(\kappa_V, \kappa_F) = +0.40$ — a genuine simultaneous 2D $(\kappa_V, \kappa_F)$ fit valid for cosets with a universal fermion coupling modifier $\kappa_F$. Effective-$\kappa$ Table 5 (p. 20, $\kappa_c = \kappa_t$) gives $|\kappa_g| = 0.99 \pm 0.07$ (used for the `MCHM14` 1D marginal sensitivity below).
- **HH contact (`arXiv:2602.23991v3`, PRL 137 (2026) 131803, Figs. 3–4 & Table 1, pp. 8–9):** $0.73 < \kappa_{2V} < 1.3$ and $-0.71 < \kappa_\lambda < 6.1$ at 95% CL; 2D best fit $(\kappa_\lambda, \kappa_{2V}) = (1.8, 1.0)$. **Crucial caveat:** Figs. 3 and 4 explicitly state *"All other $\kappa$ fixed to SM"*. In composite Higgs models, $\kappa_V, \kappa_t, \kappa_b, \kappa_\tau, \kappa_{2V}, \kappa_\lambda$ all shift simultaneously with $\xi$: in high-energy VBF $V_L V_L \to hh$ scattering, the energy-growing amplitude is proportional to $\kappa_V^2 - \kappa_{2V} = (1-\xi) - (1-2\xi) = +\xi$, which is **half** of the fixed-$\kappa_V=1$ value $1 - \kappa_{2V} = 2\xi$ (mapping $\kappa_{2V} > 0.73$ to $\xi < 0.270$ [$f > 0.474\text{ TeV}$] for the high-energy contact term alone, versus $0.135$ [$f > 0.670\text{ TeV}$] at fixed $\kappa_V=1$); likewise $gg\to HH$ shifts via $\kappa_t^2, \kappa_t\kappa_\lambda, \kappa_\lambda^2$ and $HH$ branching ratios shift with $\kappa_b, \kappa_\tau, \kappa_V, \kappa_t$. Because the unpublished multi-coupling ATLAS+CMS Run 2 likelihood workspace is unavailable, **all HH-combined and HH+STU joint numbers below are strictly illustrative sensitivities**, while the standalone single-Higgs (`single-H`) and `single-H + STU` columns are free of the fixed-coupling HH proxy.
- **EW oblique (`PDG 2026` EW review p. 43, Table 10.8):** $U=0$: $S = 0.008\pm 0.071$, $T = 0.021\pm 0.055$, $\rho = 0.92$; free-$U$: $S = 0.018\pm 0.095$, $T = 0.04\pm 0.12$, $U = -0.013\pm 0.086$ with $\rho_{ST}=0.91, \rho_{SU}=-0.66, \rho_{TU}=-0.88$.
- **Top-sector `hgg` invariant (`arXiv:1308.0559v2`, Eq. (21) & Table I, p. 5):** Verified symbolically in SymPy, $\Delta_g^{(t)} = \frac{11}{2}\frac{1 - \frac{64}{55}y_1/y_4 - \frac{6}{11}y_9/y_4}{1 - \frac{8}{5}y_1/y_4}$, giving $\Delta_g^{(t)} = 1/2$ (`MCHM4`), $3/2$ (`MCHM5`/`MCHM10`), $11/2$ (`MCHM14` $y_4$-dom), $4$ ($y_1$-dom), and $5/2$ (`5_L+14_R`, $y_1=0$). **Crucial caveat:** $c_g^{(t)} = 1 - \Delta_g^{(t)}\xi$ determines only the **top-sector contribution to $hgg$** (after top-partner cancellation), *not* the universal fermion modifier $\kappa_F = \kappa_t = \kappa_b = \kappa_\tau = \kappa_c$ (nor $c_t$ individually when light top partners mix; `arXiv:1308.0559v2` p. 5 also warns that embedding light generations in `14` induces tree-level Higgs-mediated FCNCs). Therefore, all `MCHM14` entries in the 2026 table that set $\kappa_F = 1 - \Delta_g^{(t)}\xi$ are strictly **illustrative universal-$\kappa_F$ sensitivities**; we also report the standalone 1D marginal `|\kappa_g| = 0.99 \pm 0.07` (`arXiv:2608.07332v1` Table 5) sensitivity separately.
- **`SO(6)/SO(5)` singlet mixing (verified in SymPy):** $\kappa_V = \cos\alpha\sqrt{1-\xi}$, $\kappa_{2V} = \cos^2\alpha(1-2\xi) - \sin^2\alpha\,\xi$ (reproducing `arXiv:1402.0233v3` Eq. (31) $\eta\eta VV = -\xi\, g_{hhVV}^{\rm SM}$ at $\alpha = \pi/2$).

Selected 1-sided 95% CL ($\Delta\chi^2 = 2.706$, $\xi \ge 0$) upper sensitivities on $\xi$ (and lower values of $f = v/\sqrt{\xi}$ [TeV]) at $m_\rho = 3\text{ TeV}$. Columns marked `*` are **illustrative** (fixed-other-$\kappa$ HH proxy); rows marked `†` are **illustrative** (setting universal $\kappa_F = c_g^{(t)}$ in `MCHM14`):

| Model | Single-H ($\kappa_V,\kappa_F$) [no HH] | Single-H + STU $U=0$, $\Delta T_{\rm UV}=0$ [no HH] | Single-H + STU $U=0$, $\Delta T_{\rm UV}\ge 0$ [no HH] | HH only* ($\kappa_{2V},\kappa_\lambda$) | Single-H + HH* ($f$ [TeV]) | Joint + STU* $U=0$, $\Delta T_{\rm UV}=0$ ($f$ [TeV]) | Joint + STU* $U=0$, $\Delta T_{\rm UV}\ge 0$ ($f$ [TeV]) | Joint + free-$U$* ($f$ [TeV]) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `MCHM4` | 0.0932 (0.806) | 0.0129 (2.165) | 0.0864 (0.838) | 0.1121 | 0.0737 (0.907) | 0.0127 (2.181) | 0.0692 (0.936) | 0.0125 (2.202) |
| `MCHM5` / `MCHM10` | 0.0758 (0.894) | 0.0173 (1.872) | 0.0739 (0.906) | 0.1093 | 0.0685 (0.941) | 0.0168 (1.897) | 0.0668 (0.953) | 0.0165 (1.918) |
| `MCHM14`† (`5_L+14_R`, $y_1=0$) | 0.0496 (1.105) | 0.0202 (1.732) | 0.0489 (1.113) | 0.1093 | 0.0475 (1.130) | 0.0197 (1.754) | 0.0468 (1.138) | 0.0193 (1.772) |
| `MCHM14`† (`14_L+14_R`, $y_1$-dom) | 0.0310 (1.398) | 0.0196 (1.761) | 0.0307 (1.404) | 0.1093 | 0.0305 (1.411) | 0.0193 (1.775) | 0.0302 (1.417) | 0.0190 (1.784) |
| `MCHM14`† (`14_L+14_R`, $y_4$-dom) | 0.0224 (1.646) | 0.0166 (1.913) | 0.0222 (1.651) | 0.1093 | 0.0222 (1.654) | 0.0164 (1.922) | 0.0220 (1.659) | 0.0163 (1.928) |
| `SO(6)/SO(5)` ($\sin^2\alpha=0.05$) | 0.0588 (1.015) | 0.0136 (2.114) | 0.0567 (1.034) | 0.0902 | 0.0501 (1.100) | 0.0128 (2.180) | 0.0483 (1.120) | 0.0125 (2.200) |
| `SO(6)/SO(5)` ($\sin^2\alpha=0.10$) | 0.0405 (1.223) | 0.0112 (2.329) | 0.0388 (1.250) | 0.0752 | 0.0323 (1.370) | 0.0103 (2.431) | 0.0310 (1.398) | 0.0101 (2.451) |
| `SU(4)/Sp(4)` (bilinear) | 0.0932 (0.806) | 0.0129 (2.165) | 0.0864 (0.838) | 0.1121 | 0.0737 (0.907) | 0.0127 (2.181) | 0.0692 (0.936) | 0.0125 (2.202) |

*Standalone `MCHM14` 1D marginal $|\kappa_g| = 0.99\pm 0.07$ illustrative sensitivities (`arXiv:2608.07332v1` Table 5, no correlation matrix; pure top-loop $hgg$ / with fixed SM $b$-loop $\operatorname{Re}[A_t/(A_t+A_b)] = 1.049$):* `14_L+14_R` ($y_4$-dom): $\xi < 0.0228$ ($f > 1.632\text{ TeV}$) / $0.0217$ ($1.672\text{ TeV}$); `y_1`-dom: $\xi < 0.0313$ ($1.392\text{ TeV}$) / $0.0298$ ($1.426\text{ TeV}$); `5_L+14_R` ($y_1=0$): $\xi < 0.0501$ ($1.101\text{ TeV}$) / $0.0477$ ($1.127\text{ TeV}$).

For the illustrative 2-sided fixed-$\kappa_V=1$ $\kappa_{2V}$-only interval ($\Delta\chi^2 = 3.841$, $\kappa_\lambda$ fixed), `MCHM4`/`MCHM5`/`MCHM10` give $\xi < 0.1350$ ($f > 0.670\text{ TeV}$), matching $(1 - 0.73)/2 = 0.135$ directly (versus $\xi < 0.270$, $f > 0.474\text{ TeV}$ for the simultaneous-$\kappa_V$ high-energy contact term $\kappa_V^2 - \kappa_{2V} = \xi$). In `SU(4)/Sp(4)`, converting $f_{\rm EW} > 0.806\text{ TeV}$ (single-H) via $f_{1402} = f_{\rm EW}/(2\sqrt{2})$ gives $f_{1402} > 0.2851\text{ TeV}$ ($0.3207\text{ TeV}$ with the illustrative HH proxy). Profiling $\Delta T_{\rm UV} \ge 0$ relaxes the `MCHM5` joint illustrative bound from $f > 1.897\text{ TeV}$ to $f > 0.953\text{ TeV}$ (single-H+STU: $1.872 \to 0.906\text{ TeV}$) across $m_\rho \in [2, 10]\text{ TeV}$.

### Future-Collider Illustrative Fisher Sensitivities (1-sided 95% CL $\xi$ / $f$ [TeV])
Using verbatim standalone diagonal $\kappa$-0 precisions from `arXiv:1905.03764v3` Table 3 (no correlation matrix published; HL-LHC $\kappa_t = 3.3\%$ where absent at $e^+e^-$) and 1D $\kappa_\lambda$ precisions from `arXiv:2211.11084v3` Table 1-4, **all Fisher entries below are illustrative diagonal-precision sensitivities**. For `MCHM14`, to avoid assuming $\kappa_b = \kappa_\tau = \kappa_t = c_g^{(t)}$, the primary columns use only $(\kappa_W, \kappa_Z, \kappa_g, \kappa_\lambda)$ with Table 3 $\kappa_g$ precisions (pure-top-loop $hgg$ slope $-\Delta_g^{(t)}$, leaving $b,\tau,t$ unconstrained); the universal-$\kappa_F$ toy column is shown only for comparison:

| Collider | `MCHM4` $\xi_{95}$ ($f$ [TeV]) | `MCHM5/10` $\xi_{95}$ ($f$ [TeV]) | `MCHM14` ($y_4$, $\kappa_g$-only) | `MCHM14` ($y_1$, $\kappa_g$-only) | `MCHM14` ($y_4$, univ.-$\kappa_F$ toy) |
| --- | --- | --- | --- | --- | --- |
| `LHC Run 2 (2026, Table 5)` | 0.07876 (0.88) | 0.03798 (1.26) | 0.02051 (1.72) | 0.02772 (1.48) | 0.01109 (2.34) |
| `HL-LHC` | 0.02958 (1.43) | 0.01500 (2.01) | 0.00676 (2.99) | 0.00916 (2.57) | 0.00445 (3.69) |
| `ILC-500` | 0.00550 (3.32) | 0.00377 (4.01) | 0.00261 (4.82) | 0.00331 (4.28) | 0.00130 (6.83) |
| `FCC-ee (240+365, 4 IP)` | 0.00495 (3.50) | 0.00373 (4.03) | 0.00259 (4.84) | 0.00323 (4.34) | 0.00141 (6.57) |
| `CLIC-3000` | 0.00313 (4.40) | 0.00245 (4.97) | 0.00208 (5.40) | 0.00245 (4.98) | 0.00097 (7.92) |
| `FCC-ee/eh/hh` | 0.00286 (4.60) | 0.00219 (5.26) | 0.00132 (6.79) | 0.00167 (6.02) | 0.00084 (8.48) |

---

## 4. Theorem 4: CMS Run 2+3 $(W, Y)$ Audit and Partial-Compositeness $(g_*, f)$ Exclusion Wedge

### 4.1 Audit of CMS `EXO-25-001` (`arXiv:2610.04782v1`)
CMS Run 2+3 ($207\text{ fb}^{-1}$, 13 and 13.6 TeV) bounds $W = c_{2W} g^2 m_W^2/(g_*^2 m_*^2)$ and $Y = c_{2B} g'^2 m_W^2/(g_*^2 m_*^2)$ (Eq. (2)), with Table 2 1D 95% CL intervals $Y \in [-3.9, 3.5]\times 10^{-4}$ ($W=0$) and $W \in [-2.1, 1.6]\times 10^{-4}$ ($Y=0$). Combining with the Run 2 $W\to\ell\nu$ prior $W = (-1.2^{+0.5}_{-0.6})\times 10^{-4}$ gives a truncated ($W\ge 0$) 95% Bayesian upper limit $W_{95} = 4.979\times 10^{-5}$, implying Little Higgs $m_* g_* > 7.43\text{ TeV}$ (printed Table 3: $7.0\text{ TeV}$; consistent within 6% prior to the 2D $(W, Y)$ correlation). All four Table 3 bounds (`1.2, 7.0, 7.2, 10.1 TeV`) scale uniformly by `1.15–1.20x` relative to the 2D Fig. 7 intercept line ($W/7.8\times 10^{-5} + Y/7.6\times 10^{-4} = 1$). We also note that the unconstrained Fig. 6 best fit $(W, Y) \approx (-1.9\times 10^{-4}, +8.9\times 10^{-4})$ lies at $W < 0$ (a $2.0\sigma$ pull driven by a 2022 $5.2\text{ TeV}$ dielectron candidate), violating universal heavy-vector spectral positivity ($W, Y \ge 0$). Eqs. (4)–(5) fermion-width coefficients are verified exactly ($\sum Y_f^2 = 10 \implies 5 g'^4/(12\pi g_*^2)$; $\sum T_{3f}^2 = 6 \implies 3 g^4/(12\pi g_*^2)$).

### 4.2 Rescaled 2026 Flavor/EDM Bounds, `arXiv:2507.05332v1` Appendix C, and $(g_*, f)$ Wedge
Rescaling `arXiv:1205.5803v2` Table 1 ($\Lambda = 4\pi f = 10\text{ TeV}$, $\mathcal{O}(1)$ anarchic dipole/CP phases and minimal lepton assumption Eq. (2.12)) at 80-dps Arb precision to JILA `HfF+` 2023 ($|d_e| < 4.1\times 10^{-30}\,e\cdot\text{cm}$, `arXiv:2212.11841v3`), MEG II 2025 ($\mathcal{B}(\mu^+\to e^+\gamma) < 1.5\times 10^{-13}$, `arXiv:2504.15711`), and PSI nEDM 2020 ($|d_n| < 1.8\times 10^{-26}\,e\cdot\text{cm}$, `arXiv:2001.11966v1`):

- **Electron EDM (anarchic dipole):** $f > 8.90\text{ TeV}$ (2012) $\longrightarrow$ **$f > 175.76\text{ TeV}$** (2026; $\times 19.75$ tighter), forcing $\Delta = f^2/v^2 = 5.10\times 10^5$ ($3.86\times 10^4\times$ above the standalone `MCHM5` single-H cut $\Delta = 13.19$).
- **$\mu \to e\gamma$ (anarchic dipole):** $f > 12.58\text{ TeV}$ (2012) $\longrightarrow$ **$f > 25.16\text{ TeV}$** (2026; $\times 2.00$ tighter), $\Delta = 1.04\times 10^4$.
- **Neutron EDM (`1205.5803v2` Table 1):** chromo-EDM ($d\sigma g_s G d$, $\operatorname{Im}(c)<4\times 10^{-2}$): $f > 3.98\to 5.05\text{ TeV}$; electromagnetic EDM ($d\sigma e F d$, $\operatorname{Im}(c)<3\times 10^{-2}$): $f > 4.59\to 5.83\text{ TeV}$.
- **$\epsilon_K$ ($C_4$, $\Delta F = 2$):** $m_* = g_* f > 12.91\text{ TeV}$ (all $g_*$, assuming $\mathcal{O}(1)$ anarchic phase).

For emergent IR flavor symmetry (`arXiv:2507.05332v1`, Appendix C Eqs. (C1)–(C5) & Fig. 3, pp. 13–14, with $\rho_{U,T,D} = \epsilon_{u,t,d} g_*$ and $\epsilon_{u,t,d} \le 1$), all applicable 95% CL bounds carry explicit mixing and custodial assumptions:
- **Dijet $u_R$ compositeness, Eq. (C2):** $m_*/(g_*\epsilon_u^2) \gtrsim 4.8\text{–}7.8\text{ TeV}$ (Run 3 $300\text{ fb}^{-1}$ proj.: $8.2\text{–}13\text{ TeV}$); footnote 14 notes $s$-channel spin-1 gives destructive interference ($4.8\text{ TeV}$), while Fig. 3 uses the stronger side ($7.8\text{ TeV}$).
- **Dijet $d_R$ compositeness, Eq. (C3):** $m_*/(g_*\epsilon_d^2) \gtrsim 3.0\text{–}3.6\text{ TeV}$ (Run 3 proj.: $5.1\text{–}5.8\text{ TeV}$), constraining $\epsilon_d$ independently.
- **Non-custodial $B_s \to \mu^+\mu^-$, Eq. (C4):** $m_* \gtrsim (6.5\text{–}8.3)/\epsilon_t\text{ TeV}$.
- **Custodially protected $B_d$ oscillations, Eq. (C5):** $m_* \gtrsim 6.6\text{ TeV}/(g_*\epsilon_t^2)$ (note the explicit $g_*\epsilon_t^2$ denominator).
- **Benchmarks (C6)–(C7) & leptons (C10)–(C11):** At `(C6)` ($m_*=10\text{ TeV}, g_*=3, \epsilon_u=\epsilon_t=0.7, \epsilon_d=0.8$), `C2=6.803`, `C3=5.208`, `C4=7.000`, `C5=14.700` TeV; `(C10)` $m_*\gtrsim 8 g_*\epsilon_e\text{ TeV}$ allows $\epsilon_e \le 0.42$ while `(C11)` $g_*^2\epsilon_u^2\epsilon_e^2/m_*^2 \le 4\times 10^{-3}\text{ TeV}^{-2}$ gives $7.06\times 10^{-3}$ at $\epsilon_e=0.4$ (requiring $\epsilon_e \le 0.30$). At `(C7)` ($m_*=5\text{ TeV}, g_*=3, \epsilon_t=1, \epsilon_u=0.4, \epsilon_d=0.7$), `C2=10.417`, `C3=3.401`, `C5=15.000` TeV.

**Higgs-cut and CMS $(W, Y)$ benchmark qualification:** In the $(g_*, f)$ plane ($g_* \in [1, 4\pi]$), the primary horizontal Higgs cut uses the standalone ATLAS Run 2 simultaneous $(\kappa_V, \kappa_F)$ fit (`MCHM5`: $f > 0.894\text{ TeV}$, $\Delta = 13.19$), avoiding the fixed-other-$\kappa$ HH proxy; using the illustrative `single-H + HH` proxy (`f > 0.941 TeV`, $\Delta = 14.61$) shifts the universal-only survival fraction only slightly ($48.65\% \to 48.08\%$ with HCH; $51.29\% \to 50.73\%$ with CLH). For the CMS $(W, Y)$ constraint (`arXiv:2610.04782v1` Table 3, p. 16), the **primary** composite-Higgs wedge uses **Holographic composite Higgs** with equal bulk gauge couplings ($c_{2W} = 1.9,\ c_{2B} = 3.8 \implies m_* g_* \ge 10.1\text{ TeV}$), while **custodial Little Higgs** ($c_{2W} = 1,\ c_{2B} = 1 \implies m_* g_* \ge 7.2\text{ TeV}$) is shown alongside as a lower $\mathcal{O}(1)$-coefficient comparison benchmark. For the universal-only baseline with HCH (`10.1 TeV`), CMS $(W, Y)$ ($10.1/g_*^2$) dominates for $g_* < 2.45$ (`2.4547`), PDG 2026 $S_{\rm UV}$ ($4.115/g_*$) for $2.45 < g_* < 4.60$ (`4.6014`), and single-H Higgs ($0.894\text{ TeV}$) for $g_* > 4.60$ (versus CLH `7.2 TeV`: CMS dominates for $g_* < 1.75$ [`1.7499`], $S_{\rm UV}$ for $1.75 < g_* < 4.60$; direct CMS = single-H occurs at $g_* = 3.36$ [HCH] vs $2.84$ [CLH]).

| Regime (explicit mixing & custodial assumptions) | $m_*$ bound (flavor/dijet) | $\Delta_{\rm flav}$ ($g_*=3$) | $\Delta_{\rm flav}$ ($g_*=4$) | Survival w/ HCH `10.1 TeV` | Survival w/ CLH `7.2 TeV` |
| --- | --- | --- | --- | --- | --- |
| Universal-only (no flavor/dijet; single-H $f>0.894\text{ TeV}$) | — | — | — | `48.65%` (`48.08%` w/ HH proxy) | `51.29%` (`50.73%` w/ HH proxy) |
| Partial RH univ. (`App. B`, $\epsilon_t=1$), custodial (`C5`) | $m_* \ge 6.6/g_*\text{ TeV}$ | `8.87` | `2.81` | `48.65%` (subdom. to `10.1/g_*^2`) | `51.29%` (subdom. to `7.2/g_*^2`) |
| Partial RH univ. (`App. B`, $\epsilon_t=1$), non-custodial (`C4`) | $m_* \ge 8.3$ [`6.5`] TeV | `126.26` [`77.44`] | `71.02` [`43.56`] | `38.66%` [`43.33%`] | `38.86%` [`44.32%`] |
| Full RH univ. (MFV, $\epsilon_t=\epsilon_u$ opt.), custodial (`C2+C5`) | $m_* \ge \sqrt{c_u\cdot 6.6} = 7.175$ [`5.628`] TeV | `94.35` [`58.06`] | `53.07` [`32.66`] | `41.60%` [`45.49%`] | `42.23%` [`47.00%`] |
| Full RH univ. (MFV, $\epsilon_t=\epsilon_u$ opt.), non-custodial (`C2+C4`) | $m_* \ge (c_u c_{B_s}^2 g_*)^{1/3}$ | `251.98` [`131.60`] | `171.70` [`89.67`] | `28.29%` [`36.11%`] | `28.48%` [`37.07%`] |
| Anarchic PC (2026 rescaled `1205.5803v2`, $\mathcal{O}(1)$ phases) | $f > 175.76\text{ TeV}$ ($d_e$) | `5.10e5` | `5.10e5` | **`0.00%`** | **`0.00%`** |

*(Log-box: $g_*\in[1,4\pi]$, $f\in[0.25,10]\text{ TeV}$; at $g_*=1.0$, HCH gives $f=10.1\text{ TeV}$, clamped at the box edge $10.0\text{ TeV}$. Bracketed entries show the lower/destructive ends $c_u = 4.8\text{ TeV}$, $c_{B_s} = 6.5\text{ TeV}$ versus the conservative stronger ends $c_u = 7.8\text{ TeV}$, $c_{B_s} = 8.3\text{ TeV}$ used in `arXiv:2507.05332v1` Fig. 3. In the custodial MFV case, $\epsilon_t^{\rm opt} = \epsilon_u^{\rm opt} = (6.6/(c_u g_*^2))^{1/4} = 0.554$ at $g_*=3$ and $0.480$ at $g_*=4$ for $c_u=7.8\text{ TeV}$; in the partial-universality regimes, $\epsilon_u, \epsilon_d$ must independently satisfy Eqs. (C2)–(C3).)*

---

## 5. Primary-Source Audit & Honest Limitations

`scripts/audit_literature.py` splits checks strictly into **`18/18` `checked_by_calculation`** (dynamic comparisons with tolerances, zero hardcoded `verified`/`confirmed` booleans) and **`12` `manual_reading_only`** entries.

**Limitations:**
- `arXiv:2602.23991v3` Figs. 3 and 4 hold all other $\kappa$ fixed to SM; our summary-interval HH proxy cannot propagate simultaneous shifts of $(\kappa_V, \kappa_t, \kappa_b, \kappa_\tau, \kappa_{2V}, \kappa_\lambda)$ in the unpublished ATLAS+CMS Run 2 likelihood workspace, so all HH-combined and HH+STU joint numbers (and the Fisher forecasts using standalone diagonal `arXiv:1905.03764v3` Table 3 precisions without a covariance matrix) are strictly **illustrative sensitivities**.
- In `MCHM14`, `arXiv:1308.0559v2` Eq. (21) & Table I determine only the top-sector contribution $c_g^{(t)}$ to $hgg$, not universal $\kappa_F$ or independent $b, \tau$ Yukawas; hence universal-$\kappa_F$ `MCHM14` rows are marked illustrative, and our primary Fisher/1D sensitivity columns use $\kappa_g$ only (plus direct $Q=5/3$ top-partner searches beyond `arXiv:2408.08789v2` $m_T > 2.1\text{ TeV}$ are not scanned).
- The $\Gamma_\rho/m_\rho = 0.5$ width comparison in §2.3 is illustrative and ansatz-dependent on the finite-width Breit–Wigner prescription.
- `arXiv:2605.04800v2` (Faraggi, Corfu 2025) frames heterotic string orbifold implications and a 50–60 TeV hadron collider conceptually, without quantitative EFT/unitarity bounds to recompute.
- Our rescaled flavor/EDM bounds assume $\mathcal{O}(1)$ anarchic NDA operator coefficients as in `arXiv:1205.5803v2` Table 1; CP-aligned or emergent-IR flavor-symmetric setups (`arXiv:2507.05332v1` Appendix C) shift the bounds according to the explicit $\epsilon_{u,d,t}$ and custodial assumptions tabulated in §4.2.
- Note an apparent minor header typo observed during source inspection of `arXiv:1905.03764v3` Table 3 (`CLIC 380 15000 3000` for `1500`), without affecting any numerical entry.
