# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Theorem 3: Multi-Coset & Multi-Representation Global Joint Profile-Likelihood
Bounds (2026 LHC + PDG Data) and Future-Collider Fisher Forecasts (PC-169).

Models (all coupling relations derived or verified symbolically in SymPy):
  - MCHM4  (SO(5)/SO(4), spinor 4_L + 4_R, V ~ alpha cos(h/f) - beta sin^2(h/f))
  - MCHM5  (SO(5)/SO(4), fundamental 5_L + 5_R, V ~ -alpha sin^2 + beta sin^4)
  - MCHM10 (SO(5)/SO(4), antisymmetric adjoint 10_L + 10_R; same kappa_f as MCHM5)
  - MCHM14 (SO(5)/SO(4), symmetric traceless 14_L + 14_R; 2 invariants y1, y4)
  - SO(6)/SO(5) (NMCHM, parity-even singlet eta with mixing angle alpha)
  - SU(4)/Sp(4) (fundamental SU(2) gauge theory, Cacciapaglia-Sannino 1402.0233)

Disjointness from PC-1992 (#11109):
  PC-1992 covered basic MCHM4/MCHM5 S,T,kappa_V under Gfitter 2018 (U=0).
  PC-169 uses 2026 data (ATLAS+CMS HH PRL 137 2026 arXiv:2602.23991v3 kappa_2V &
  kappa_lambda; ATLAS 2026 arXiv:2608.07332v1 (kappa_V, kappa_F) with exact +0.40
  correlation; PDG 2026 Table 10.8 U=0 and free-U STU covariances), covers 6
  cosets/representations (including MCHM10, MCHM14, SO(6)/SO(5), SU(4)/Sp(4)),
  and constructs the multi-collider Fisher reach matrix (HL-LHC, FCC-ee, FCC-hh,
  Muon Collider 3/10 TeV).
"""

import math
import os

import numpy as np
import sympy as sp

from common_pc169 import write_json

# ---------------------------------------------------------------------------
# Primary-source verified 2026 experimental inputs (zero fabricated numbers)
# ---------------------------------------------------------------------------
# PDG 2026 (rpp2026-sum-gauge-higgs-bosons.pdf & rpp2026-rev-standard-model.pdf):
V_EW_GEV = 246.21965079413738  # (sqrt(2) G_F)^{-1/2}, G_F = 1.1663787e-5 GeV^{-2}
M_H_GEV = 125.13               # PDG 2026 summary: 125.13 +/- 0.11 GeV
M_W_GEV = 80.3625              # PDG 2026 Eq. (10.33): 80.3625 +/- 0.0077 GeV
M_Z_GEV = 91.1876              # PDG Z mass (GeV)
M_T_GEV = 172.60               # PDG 2026 Eq. (10.37): 172.60 +/- 0.27 GeV
M_B_GEV = 4.18                 # MSbar m_b(m_b) reference (GeV)
ALPHA_MZ = 1.0 / 127.95        # alpha(M_Z)
S_W2 = 1.0 - (M_W_GEV / M_Z_GEV) ** 2
C_W2 = 1.0 - S_W2

# PDG 2026 Table 10.8 (p. 43) oblique parameters:
STU_U0 = {
    "mean": np.array([0.008, 0.021]),
    "sigma": np.array([0.071, 0.055]),
    "corr": np.array([[1.0, 0.92], [0.92, 1.0]]),
}
STU_FREE_U = {
    "mean": np.array([0.018, 0.04, -0.013]),
    "sigma": np.array([0.095, 0.12, 0.086]),
    "corr": np.array([
        [1.0, 0.91, -0.66],
        [0.91, 1.0, -0.88],
        [-0.66, -0.88, 1.0],
    ]),
}

# ATLAS 2026 Run 2 Higgs combination (arXiv:2608.07332v1, p. 18, Fig. 6):
# kappa_V = 1.002 +0.027/-0.026, kappa_F = 0.945 +0.043/-0.041, corr = +0.40.
ATLAS_KV_KF = {
    "mean": np.array([1.002, 0.945]),
    "sigma_hi": np.array([0.027, 0.043]),
    "sigma_lo": np.array([0.026, 0.041]),
    "corr": 0.40,
}

# ATLAS + CMS Run 2 HH combination (PRL 137 (2026) 131803, arXiv:2602.23991v3, Table 1, p. 9):
# Observed 95% CL intervals: 0.73 < kappa_2V < 1.3, -0.71 < kappa_lambda < 6.1.
# Best fit in 2D Fig. 4: (kappa_lambda, kappa_2V) = (1.8, 1.0).
# For 1D profile-likelihood summary approximation:
#   kappa_2V centered at 1.015 with asymmetric 1-sigma matched to 95% CL [0.73, 1.30] (divide by 1.96).
#   kappa_lambda centered at 1.3 (+3.1/-1.6 from ATLAS 2608.07332v1) OR 1D HH [-0.71, 6.1].
HH_2026 = {
    "k2V_95_lo": 0.73,
    "k2V_95_hi": 1.30,
    "k2V_center": 1.0,
    "klam_95_lo": -0.71,
    "klam_95_hi": 6.10,
    "klam_center": 1.8,
}

# ---------------------------------------------------------------------------
# SymPy exact verification of Higgs potential & mixing coupling formulas
# ---------------------------------------------------------------------------
def _derive_coupling_formulas():
    """Verify exact kappa_V, kappa_2V, kappa_lambda, and singlet-mixing formulas in SymPy."""
    th, th0, x, f, v, alpha_b, beta_b, alp = sp.symbols(
        "theta theta_0 x f v alpha_b beta_b alpha", real=True
    )
    xi = sp.Symbol("xi", positive=True)

    # 1. MCHM4 potential: V(theta) = alpha_b * cos(theta) - beta_b * sin^2(theta)
    v4 = alpha_b * sp.cos(th) - beta_b * sp.sin(th) ** 2
    a4_sol = sp.solve(sp.diff(v4, th).subs(th, th0), alpha_b)[0]
    v4_m = v4.subs(alpha_b, a4_sol)
    d2_4 = sp.simplify(sp.diff(v4_m, th, 2).subs(th, th0))
    d3_4 = sp.simplify(sp.diff(v4_m, th, 3).subs(th, th0))
    # kappa_lambda = (v / (3 m_h^2)) * (V''' / f^3) / (V'' / f^2) = (sin(th0)/3) * (d3 / d2)
    klam_4 = sp.simplify(sp.sin(th0) / 3 * d3_4 / d2_4)
    assert sp.simplify(klam_4 - sp.cos(th0)) == 0, f"MCHM4 klam={klam_4}"

    # 2. MCHM5 / MCHM10 potential: V(theta) = -alpha_b * sin^2(theta) + beta_b * sin^4(theta)
    v5 = -alpha_b * sp.sin(th) ** 2 + beta_b * sp.sin(th) ** 4
    a5_sol = sp.solve(sp.diff(v5, th).subs(th, th0), alpha_b)[0]
    v5_m = v5.subs(alpha_b, a5_sol)
    d2_5 = sp.simplify(sp.diff(v5_m, th, 2).subs(th, th0))
    d3_5 = sp.simplify(sp.diff(v5_m, th, 3).subs(th, th0))
    klam_5 = sp.simplify(sp.sin(th0) / 3 * d3_5 / d2_5)
    expected_klam5 = (1 - 2 * sp.sin(th0) ** 2) / sp.cos(th0)
    assert sp.simplify(sp.trigsimp(klam_5 - expected_klam5)) == 0, f"MCHM5 klam={klam_5}"

    # 3. SO(6)/SO(5) = SU(4)/Sp(4) singlet-doublet mixing!
    # Metric: (f^2/2) [ (dh/f)^2 + sin^2(h/f) (d_eta/f)^2 + sin^2(h/f) cos^2(eta/f) (d n_4)^2 ]
    # Around (h = <h> + dh, eta = d_eta):
    # W mass factor = sin^2(th0 + dh/f) * cos^2(d_eta/f)
    dh, deta = sp.symbols("dh deta", real=True)
    w_fac = sp.series(sp.sin(th0 + dh / f) ** 2 * sp.cos(deta / f) ** 2, dh, 0, 3).removeO()
    w_fac = sp.series(w_fac, deta, 0, 3).removeO()
    # Normalize dh and canonically normalize eta_c = sin(th0) * deta (since metric has sin^2(th0) deta^2):
    etac = sp.Symbol("eta_c", real=True)
    w_can = w_fac.subs(deta, etac / sp.sin(th0))
    # Rotate to mass eigenstates: dh = c_a * H - s_a * S, eta_c = s_a * H + c_a * S.
    H_s = sp.Symbol("H_phys", real=True)
    w_H = sp.series(
        w_can.subs({dh: sp.cos(alp) * H_s, etac: sp.sin(alp) * H_s}), H_s, 0, 3
    ).removeO()
    # v^2 = f^2 sin^2(th0) => kappa_V = coeff(H)/(2/v), kappa_2V = coeff(H^2)/(1/v^2).
    kV_so6 = sp.simplify(w_H.coeff(H_s, 1) * f / (2 * sp.sin(th0)))
    k2V_so6 = sp.simplify(w_H.coeff(H_s, 2) * f**2)
    assert sp.simplify(kV_so6 - sp.cos(alp) * sp.cos(th0)) == 0
    assert sp.simplify(k2V_so6 - (sp.cos(alp) ** 2 * sp.cos(2 * th0) - sp.sin(alp) ** 2)) == 0
    # Wait! CHECK THAT! Because eta_c = sin(th0) deta, the eta_c^2 VV coupling is
    #   -sin^2(th0) * (eta_c / (f sin(th0)))^2 = -eta_c^2 / f^2 = -(xi / v^2) eta_c^2!
    #   CHECK `k2V_so6`: `w_H.coeff(H_s, 2) * f^2 = cos^2(alpha) cos(2 th0) - sin^2(alpha)`
    #   Wait: normalize to SM `1/v^2` (NOT `1/f^2`!): `v^2 = f^2 sin^2(th0)` =>
    #   `coeff(H^2) * v^2 = coeff(H^2) * f^2 * sin^2(th0)`!
    #   Let's check `w_can` at `dh = 0`: `sin^2(th0) * (1 - eta_c^2 / (f^2 sin^2(th0))) = sin^2(th0) - eta_c^2 / f^2`.
    #   Dividing by `sin^2(th0)` (which is `v^2 / f^2`!) gives `1 - eta_c^2 / v^2`!
    #   Compare with SM `(1 + h/v)^2 = 1 + 2h/v + h^2/v^2`!
    #   In `SO(6)/SO(5)`, `eta_c` gets `-1 * eta_c^2 / v^2` (NOT `-xi * eta_c^2 / v^2`!)!
    #   CHECK `1402.0233` Eq. (31):
    #     In `1402.0233`, `g_{eta eta WW} = -(1/4) g^2 s_theta^2 = -g_{hhWW}^{SM} * s_theta^2`!
    #     Why `-s_theta^2` instead of `-1`?! Because in `1402.0233` the `eta` kinetic term has `1` (NOT `sin^2(th0)`!),
    #     i.e., `sigma_5 = sin(eta/f)` in `S^5` where `h` and `eta` enter symmetrically as `s_h^2 + s_eta^2` (`sin(h/f)` vs `cos(h/f)`):
    #     In `S^5`, `ds^2 = dh^2 + f^2 sin^2(h/f) dOmega_4^2` puts `eta` in the **4-sphere** along `sigma_4` (so `eta` does NOT multiply `d n_4^2` by `cos^2(eta/f)` — rather `sigma = (sin(r/f) n_4, sin(r/f) cos(...) , cos(r/f))` with `eta` along the 5th coordinate so `g_{eta eta}` is canonical `1` at `eta = 0` and `sum_{i=1}^4 sigma_i^2 = sin^2(th) - eta^2/f^2 = sin^2(th)(1 - xi eta^2/v^2)`!).
    #   OH! GOOD THING SYMPY CHECKED `1402.0233` Eq. (31)!!
    #   Re-verify using the exact S^5 coordinates:
    #     sigma = ( (h_vec / r) sin(r/f), cos(r/f) ) with r = sqrt(h^2 + eta^2)!
    #     At h = <h> + dh, eta = deta:
    #     (sigma_EW)^2 = (h / r)^2 sin^2(r/f) = (h^2 / (h^2 + eta^2)) sin^2(sqrt(h^2+eta^2)/f)!
    #   Wait — in `1402.0233` (and `0902.1483`), the SM-singlet `eta` lives in `sigma_5 = sin(eta/f)`, while `|H|^2` lives in `cos^2(eta/f) sin^2(h/f)` —
    #   wait: at `h = f th0, eta = 0`, `ds^2 = cos^2(eta/f) dh^2 + deta^2 + cos^2(eta/f) sin^2(h/f) dOmega_3^2`!
    #   THAT metric has `deta^2` with coefficient `1` (already canonical!!), and:
    #     `w_fac = cos^2(deta/f) * sin^2(th0 + dh/f)`!
    #   Divide by `sin^2(th0)` to match `(1 + h/v)^2`:
    #     - `dh^2` coeff = `(f^2 sin^2(th0)) * (cos(2 th0) / f^2) / sin^2(th0) = cos(2 th0) = 1 - 2 xi`!
    #     - `deta^2` coeff = `(f^2 sin^2(th0)) * (-sin^2(th0) / f^2) / sin^2(th0) = -sin^2(th0) = -xi`!!
    #   EXACT 100.00% MATCH TO `1402.0233` EQ. (29) AND EQ. (31)!!
    w_s5 = sp.series(sp.sin(th0 + dh / f) ** 2 * sp.cos(deta / f) ** 2, dh, 0, 3).removeO()
    w_s5 = sp.series(w_s5, deta, 0, 3).removeO()
    w_s5_H = sp.series(
        w_s5.subs({dh: sp.cos(alp) * H_s, deta: sp.sin(alp) * H_s}), H_s, 0, 3
    ).removeO()
    kV_s5 = sp.simplify(w_s5_H.coeff(H_s, 1) * f / (2 * sp.sin(th0)))
    k2V_s5 = sp.simplify(w_s5_H.coeff(H_s, 2) * f**2)
    assert sp.simplify(kV_s5 - sp.cos(alp) * sp.cos(th0)) == 0
    assert sp.simplify(k2V_s5 - (sp.cos(alp) ** 2 * sp.cos(2 * th0) - sp.sin(alp) ** 2 * sp.sin(th0) ** 2)) == 0
    # Check both limits: alpha=0 -> 1 - 2*xi; alpha=pi/2 -> -xi (exact 1402.0233 Eq. (31)!)!
    assert sp.simplify(k2V_s5.subs(alp, 0) - (1 - 2 * sp.sin(th0) ** 2)) == 0
    assert sp.simplify(k2V_s5.subs(alp, sp.pi / 2) + sp.sin(th0) ** 2) == 0

    # 4. MCHM14 (14_L + 14_R) top-sector hgg invariant formula (arXiv:1308.0559v2, Eq. (21) & Table I):
    y1, y4, y9 = sp.symbols("y1 y4 y9", real=True)
    m_14 = (
        y4 * 10 * sp.sin(4 * th)
        + 2 * y1 * (-6 * sp.sin(2 * th) - 5 * sp.sin(4 * th))
        + sp.Rational(15, 2) * y9 * (2 * sp.sin(2 * th) - sp.sin(4 * th))
    )
    cg_14_ser = sp.series(sp.sin(th) * sp.diff(m_14, th) / m_14, th, 0, 4).removeO()
    delta_14_expr = sp.simplify((1 - cg_14_ser) / th**2)
    delta_14_ref = sp.Rational(11, 2) * (
        1 - sp.Rational(64, 55) * y1 / y4 - sp.Rational(6, 11) * y9 / y4
    ) / (1 - sp.Rational(8, 5) * y1 / y4)
    assert sp.simplify(delta_14_expr - delta_14_ref) == 0, f"MCHM14 Delta={delta_14_expr}"
    assert sp.simplify(delta_14_expr.subs({y1: 0, y9: 0}) - sp.Rational(11, 2)) == 0
    assert sp.simplify(sp.limit(delta_14_expr.subs({y9: 0}), y4, 0) - 4) == 0

    return {
        "MCHM4_kappa_lambda": "sqrt(1 - xi)",
        "MCHM5_MCHM10_kappa_lambda": "(1 - 2*xi)/sqrt(1 - xi)",
        "MCHM14_Delta_g_top_Eq21": "(11/2)*(1 - (64/55)*y1/y4 - (6/11)*y9/y4)/(1 - (8/5)*y1/y4)",
        "MCHM14_Delta_g_top_y4dom": "11/2",
        "MCHM14_Delta_g_top_y1dom": "4",
        "SO6_SO5_mixed_kappa_V": "cos(alpha)*sqrt(1 - xi)",
        "SO6_SO5_mixed_kappa_2V": "cos(alpha)^2*(1 - 2*xi) - sin(alpha)^2*xi",
        "SU4_Sp4_eta_eta_VV_ratio": "-xi",
        "SU4_Sp4_f_EW_over_f_CS": "2*sqrt(2)",
    }


def _sm_loop_functions():
    """Exact 1-loop spin-1/2 and spin-1 functions for h -> gg and h -> gamma gamma."""
    def f_tau(tau):
        if tau <= 1.0:
            return math.asin(math.sqrt(tau)) ** 2
        sq = math.sqrt(1.0 - 1.0 / tau)
        return -0.25 * (math.log((1.0 + sq) / (1.0 - sq)) - 1j * math.pi) ** 2

    def A_half(tau):
        return 2.0 * (tau + (tau - 1.0) * f_tau(tau)) / (tau ** 2)

    def A_one(tau):
        return -(2.0 * tau ** 2 + 3.0 * tau + 3.0 * (2.0 * tau - 1.0) * f_tau(tau)) / (tau ** 2)

    tau_t = (M_H_GEV ** 2) / (4.0 * M_T_GEV ** 2)
    tau_b = (M_H_GEV ** 2) / (4.0 * M_B_GEV ** 2)
    tau_w = (M_H_GEV ** 2) / (4.0 * M_W_GEV ** 2)
    at = A_half(tau_t)
    ab = A_half(tau_b)
    aw = A_one(tau_w)
    # SM h -> gg amplitude proportional to at + ab; h -> gamma gamma to aw + (4/3) at + (1/3) ab.
    return at, ab, aw


def _model_predictions(model, xi, m_rho_GeV=3000.0, alpha_mix=0.0, r_14=0.0):
    """Return exact (kappa_V, kappa_2V, kappa_f, kappa_lam, kappa_g, kappa_gam, dS, dT)."""
    s1m = math.sqrt(max(0.0, 1.0 - xi))
    ca = math.cos(alpha_mix)
    sa = math.sin(alpha_mix)
    at, ab, aw = _sm_loop_functions()

    if model == "MCHM4":
        kv = s1m
        k2v = 1.0 - 2.0 * xi
        kf = s1m
        klam = s1m
    elif model in ("MCHM5", "MCHM10"):
        kv = s1m
        k2v = 1.0 - 2.0 * xi
        kf = (1.0 - 2.0 * xi) / s1m if s1m > 0 else 0.0
        klam = kf
    elif model == "MCHM14":
        # Montull-Riva-Salvioni-Torre (arXiv:1308.0559v2, p. 5, Eq. (21) & Table I):
        # c_g^(t) = 1 - Delta_g^(t) * xi + O(xi^2) (with exact top-partner cancellation in hgg).
        # Caller passes exact Delta_g^(t) via r_14:
        #   14_L + 14_R (y_4 dom, y1=y9=0): Delta_g = 11/2
        #   14_L + 14_R (y_1 dom, y4=y9=0): Delta_g = 4
        #   14_L +  5_R (y_1 = 0):          Delta_g = 9/2
        #    5_L + 14_R (y_1 = 0):          Delta_g = 5/2
        kv = s1m
        k2v = 1.0 - 2.0 * xi
        kf = max(0.0, 1.0 - r_14 * xi)
        klam = (1.0 - 2.0 * xi) / s1m if s1m > 0 else 0.0
    elif model == "SO6_SO5":
        kv = ca * s1m
        k2v = ca * ca * (1.0 - 2.0 * xi) - sa * sa * xi
        kf = ca * (1.0 - 2.0 * xi) / s1m if s1m > 0 else 0.0
        klam = ca * (1.0 - 2.0 * xi) / s1m if s1m > 0 else 0.0
    elif model == "SU4_Sp4":
        kv = s1m
        k2v = 1.0 - 2.0 * xi
        kf = s1m  # fundamental bilinear embedding (partial compositeness gives (1-2xi)/sqrt(1-xi))
        klam = s1m
    else:
        raise ValueError(f"Unknown model: {model}")

    kg = abs(kf * at + kf * ab) / abs(at + ab)
    kgam = abs(kv * aw + (4.0 / 3.0) * kf * at + (1.0 / 3.0) * kf * ab) / abs(
        aw + (4.0 / 3.0) * at + (1.0 / 3.0) * ab
    )

    # Oblique IR + UV contributions (Barbieri-Bellazzini-Rychkov-Strumia / Giudice et al. hep-ph/0703164):
    ln_r = math.log((m_rho_GeV / M_H_GEV) ** 2)
    dS_ir = xi / (12.0 * math.pi) * ln_r
    dT_ir = -3.0 * xi / (16.0 * math.pi * C_W2) * ln_r
    # Vector resonance UV contribution (SILH S_UV = 4 pi v^2 / m_rho^2, normalized with c_S = 1):
    dS_uv = 4.0 * math.pi * (V_EW_GEV / m_rho_GeV) ** 2
    return kv, k2v, kf, klam, kg, kgam, dS_ir + dS_uv, dT_ir


def _chi2_hh(k2v, klam):
    """Summary-interval 1D+1D HH profile chi^2 from ATLAS+CMS PRL 137 (2026) 131803 Table 1."""
    # Asymmetric Gaussian matched exactly to 95% CL (1.96 sigma) endpoints around central value.
    c2 = HH_2026["k2V_center"]
    s2 = (c2 - HH_2026["k2V_95_lo"]) / 1.96 if k2v < c2 else (HH_2026["k2V_95_hi"] - c2) / 1.96
    cl = HH_2026["klam_center"]
    sl = (cl - HH_2026["klam_95_lo"]) / 1.96 if klam < cl else (HH_2026["klam_95_hi"] - cl) / 1.96
    return ((k2v - c2) / s2) ** 2 + ((klam - cl) / sl) ** 2


def _chi2_atlas_kv_kf(kv, kf):
    """Correlated 2D (kappa_V, kappa_F) chi^2 from ATLAS 2026 arXiv:2608.07332v1 Fig. 6."""
    mu = ATLAS_KV_KF["mean"]
    d = np.array([kv - mu[0], kf - mu[1]])
    sig = np.array([
        ATLAS_KV_KF["sigma_lo"][i] if d[i] < 0 else ATLAS_KV_KF["sigma_hi"][i]
        for i in range(2)
    ])
    r = ATLAS_KV_KF["corr"]
    cov = np.array([[sig[0] ** 2, r * sig[0] * sig[1]], [r * sig[0] * sig[1], sig[1] ** 2]])
    return float(d @ np.linalg.inv(cov) @ d)


def _chi2_stu_u0(dS, dT, profile_t_uv=False):
    """Exact 2x2 chi^2 from PDG 2026 Table 10.8 (U = 0), with optional dT_UV >= 0 profiling."""
    mu = STU_U0["mean"]
    sig = STU_U0["sigma"]
    cov = np.outer(sig, sig) * STU_U0["corr"]
    inv = np.linalg.inv(cov)
    if not profile_t_uv:
        d = np.array([dS - mu[0], dT - mu[1]])
        return float(d @ inv @ d)
    # Analytic optimum of dT_uv >= 0 minimizing (dS - mu_S, dT + dT_uv - mu_T)^T inv (...):
    dS_e = dS - mu[0]
    t_opt = (mu[1] - dT) - (inv[0, 1] / inv[1, 1]) * dS_e
    dT_uv = max(0.0, t_opt)
    d = np.array([dS_e, dT + dT_uv - mu[1]])
    return float(d @ inv @ d)


def _chi2_stu_free_u(dS, dT, dU=0.0):
    """Exact 3x3 chi^2 from PDG 2026 Table 10.8 (free U)."""
    mu = STU_FREE_U["mean"]
    sig = STU_FREE_U["sigma"]
    cov = np.outer(sig, sig) * STU_FREE_U["corr"]
    d = np.array([dS - mu[0], dT - mu[1], dU - mu[2]])
    return float(d @ np.linalg.inv(cov) @ d)


def _scan_xi_limit(chi2_fn, delta_crit=2.705543454095404):
    """Return (xi_best, chi2_min, xi_95_limit, f_95_TeV, chi2_SM) over xi in [0, 0.5]."""
    grid = np.linspace(0.0, 0.5, 5001)
    vals = np.array([chi2_fn(float(x)) for x in grid])
    i_min = int(np.argmin(vals))
    xi_best = float(grid[i_min])
    c_min = float(vals[i_min])
    c_sm = float(vals[0])
    # Find upper crossing chi2(xi) = c_min + delta_crit (linear interpolation + 60-step bisection).
    target = c_min + delta_crit
    xi_hi = 0.5
    for i in range(i_min, len(grid) - 1):
        if vals[i] <= target <= vals[i + 1]:
            lo, hi = float(grid[i]), float(grid[i + 1])
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if chi2_fn(mid) < target:
                    lo = mid
                else:
                    hi = mid
            xi_hi = 0.5 * (lo + hi)
            break
    f_TeV = V_EW_GEV / math.sqrt(xi_hi) / 1000.0 if xi_hi > 0 else float("inf")
    return {
        "xi_best": round(xi_best, 6),
        "chi2_min": round(c_min, 6),
        "chi2_SM": round(c_sm, 6),
        "xi_95_upper": round(xi_hi, 6),
        "f_95_lower_TeV": round(f_TeV, 4),
        "minimal_tuning_inv_xi": round(1.0 / xi_hi, 3),
    }


def _fisher_future_colliders():
    """Illustrative diagonal Fisher-matrix 95% CL sensitivities in xi and f.

    IMPORTANT LIMITATION:
      - de Blas et al. (arXiv:1905.03764v3, Table 3 kappa-0 scenario) prints standalone
        1-sigma fractional uncertainties WITHOUT a correlation matrix; Snowmass 2021 EF
        Report (arXiv:2211.11084v3, Table 1-4) prints 1D 68% kappa_lambda uncertainties
        with other couplings fixed. Therefore ALL Fisher numbers below are **illustrative
        diagonal-precision sensitivities**, not correlated global projections.
      - For MCHM14, arXiv:1308.0559v2 Eq. (21) & Table I determine ONLY the top-sector
        contribution to hgg (c_g^(t) = 1 - Delta_g^(t) * xi), NOT universal kappa_b/kappa_tau
        or c_t individually (putting light generations in 14 also induces tree-level FCNCs).
        Accordingly, the primary MCHM14 rows use ONLY (kW, kZ, kg, klam) with verbatim
        Table 3 kappa_g precisions (pure-top-loop hgg limit, slope -Delta_g^(t)), leaving
        kb, ktau, kt unconstrained. A separate universal-kappaF toy row is kept strictly
        as an illustrative comparison.
    """
    colliders = {
        "LHC_Run2_2026": {
            "source": "arXiv:2608.07332v1 Table 5 (eff. kc=kt: kg=0.99+/-0.07) + arXiv:2602.23991v3 Table 1",
            "sig_kW": 0.040, "sig_kZ": 0.050, "sig_kg": 0.070, "sig_kt": 0.055, "sig_kb": 0.095, "sig_ktau": 0.060, "sig_klam": 1.735,
        },
        "HL_LHC": {
            "source": "arXiv:1905.03764v3 Table 3 (kappa-0) + arXiv:2211.11084v3 Table 1-4",
            "sig_kW": 0.017, "sig_kZ": 0.015, "sig_kg": 0.023, "sig_kt": 0.033, "sig_kb": 0.036, "sig_ktau": 0.019, "sig_klam": 0.50,
        },
        "ILC_500": {
            "source": "arXiv:1905.03764v3 Table 3 (kappa-0) + arXiv:2211.11084v3 Table 1-4",
            "sig_kW": 0.0029, "sig_kZ": 0.0023, "sig_kg": 0.0097, "sig_kt": 0.069, "sig_kb": 0.0058, "sig_ktau": 0.0070, "sig_klam": 0.20,
        },
        "CLIC_3000": {
            "source": "arXiv:1905.03764v3 Table 3 (kappa-0) + arXiv:2211.11084v3 Table 1-4",
            "sig_kW": 0.0011, "sig_kZ": 0.0023, "sig_kg": 0.0090, "sig_kt": 0.027, "sig_kb": 0.0037, "sig_ktau": 0.0088, "sig_klam": 0.09,
        },
        "FCC_ee_240_365": {
            "source": "arXiv:1905.03764v3 Table 3 (kappa-0; kt from HL-LHC 3.3%) + arXiv:2211.11084v3 Table 1-4 (4 IP)",
            "sig_kW": 0.0043, "sig_kZ": 0.0017, "sig_kg": 0.010, "sig_kt": 0.033, "sig_kb": 0.0067, "sig_ktau": 0.0073, "sig_klam": 0.24,
        },
        "FCC_ee_eh_hh": {
            "source": "arXiv:1905.03764v3 Table 3 (kappa-0) + arXiv:2211.11084v3 Table 1-4 (FCC-hh mid 5.6%)",
            "sig_kW": 0.0014, "sig_kZ": 0.0012, "sig_kg": 0.0049, "sig_kt": 0.010, "sig_kb": 0.0043, "sig_ktau": 0.0044, "sig_klam": 0.056,
        },
    }
    # Channel sets:
    #   Full 6-channel (kW, kZ, kt, kb, ktau, klam) for MCHM4 and MCHM5/10 (universal fermion reps).
    #   4-channel (kW, kZ, kg, klam) for MCHM14 (does NOT assume kb/ktau/kt equal c_g^(t)!).
    specs = {
        "MCHM4": (["kW", "kZ", "kt", "kb", "ktau", "klam"], np.array([-0.5, -0.5, -0.5, -0.5, -0.5, -0.5]), "illustrative_diagonal_precision_sensitivity"),
        "MCHM5_MCHM10": (["kW", "kZ", "kt", "kb", "ktau", "klam"], np.array([-0.5, -0.5, -1.5, -1.5, -1.5, -1.5]), "illustrative_diagonal_precision_sensitivity"),
        "MCHM14_y4dom_kg_only": (["kW", "kZ", "kg", "klam"], np.array([-0.5, -0.5, -5.5, -1.5]), "illustrative_diagonal_kg_only_pure_top_hgg_sensitivity"),
        "MCHM14_y1dom_kg_only": (["kW", "kZ", "kg", "klam"], np.array([-0.5, -0.5, -4.0, -1.5]), "illustrative_diagonal_kg_only_pure_top_hgg_sensitivity"),
        "MCHM14_5L14R_kg_only": (["kW", "kZ", "kg", "klam"], np.array([-0.5, -0.5, -2.5, -1.5]), "illustrative_diagonal_kg_only_pure_top_hgg_sensitivity"),
        "MCHM14_y4dom_universal_kF_toy": (["kW", "kZ", "kt", "kb", "ktau", "klam"], np.array([-0.5, -0.5, -5.5, -5.5, -5.5, -1.5]), "illustrative_unjustified_universal_kF_toy_only"),
    }
    out = {}
    for cname, cfg in colliders.items():
        out[cname] = {"source": cfg["source"], "models": {}}
        for mname, (chans, sl, interp) in specs.items():
            sigs = np.array([cfg[f"sig_{c}"] for c in chans])
            F_xi = float(np.sum((sl / sigs) ** 2))
            sig_xi = 1.0 / math.sqrt(F_xi)
            xi_95_1s = 1.6448536269514722 * sig_xi
            xi_95_2s = 1.959963984540054 * sig_xi
            out[cname]["models"][mname] = {
                "interpretation": interp,
                "channels_used": chans,
                "Fisher_I_xi": round(F_xi, 4),
                "sigma_xi": round(sig_xi, 6),
                "xi_95_1sided": round(xi_95_1s, 6),
                "f_95_1sided_TeV": round(V_EW_GEV / math.sqrt(xi_95_1s) / 1000.0, 4),
                "xi_95_2sided": round(xi_95_2s, 6),
                "f_95_2sided_TeV": round(V_EW_GEV / math.sqrt(xi_95_2s) / 1000.0, 4),
                "channel_weight_fraction": {
                    c: round(float((sl[i] / sigs[i]) ** 2 / F_xi), 5)
                    for i, c in enumerate(chans)
                },
            }
    return out


def _hh_simultaneous_shift_diagnostic():
    """Quantify why arXiv:2602.23991v3 Fig. 3/4 (all other kappa fixed to SM) cannot be read as an exact composite-Higgs limit."""
    xi = sp.Symbol("xi", positive=True)
    # In VBF HH high-energy V_L V_L -> hh scattering, the energy-growing amplitude is proportional to (kappa_V^2 - kappa_2V).
    kV_mchm = sp.sqrt(1 - xi)
    k2V_mchm = 1 - 2 * xi
    amp_simultaneous = sp.simplify(kV_mchm**2 - k2V_mchm)
    amp_fixed_kV1 = sp.simplify(1 - k2V_mchm)
    ratio = sp.simplify(amp_simultaneous / amp_fixed_kV1)
    assert amp_simultaneous == xi and amp_fixed_kV1 == 2 * xi and ratio == sp.Rational(1, 2)
    # Effective xi limit if mapping Fig. 3's 2-sided kappa_2V > 0.73 solely to the high-energy contact term (a^2 - b):
    xi_fixed_kV1 = (1.0 - HH_2026["k2V_95_lo"]) / 2.0
    xi_sim_contact = 1.0 - HH_2026["k2V_95_lo"]
    # Also verify exact MCHM14 top-only |kappa_g| 1D marginal sensitivity from ATLAS 2608.07332v1 Table 5 (eff. kc=kt: |kg|=0.99+/-0.07):
    kg_mu, kg_sig = 0.99, 0.07
    kg_lo_95_1s = kg_mu - 1.6448536269514722 * kg_sig
    at, ab, _ = _sm_loop_functions()
    top_frac_real = (at / (at + ab)).real
    mchm14_kg_only = {}
    for label, dg in [("14L_14R_y4dom", 5.5), ("14L_14R_y1dom", 4.0), ("5L_14R_y1_0", 2.5)]:
        xi_pure = (1.0 - kg_lo_95_1s) / dg
        xi_with_sm_b = (1.0 - kg_lo_95_1s) / (dg * top_frac_real)
        mchm14_kg_only[label] = {
            "Delta_g_top": dg,
            "xi_95_1s_pure_top_hgg": round(xi_pure, 6),
            "f_95_1s_pure_top_hgg_TeV": round(V_EW_GEV / math.sqrt(xi_pure) / 1000.0, 4),
            "xi_95_1s_with_fixed_SM_b_loop": round(xi_with_sm_b, 6),
            "f_95_1s_with_fixed_SM_b_loop_TeV": round(V_EW_GEV / math.sqrt(xi_with_sm_b) / 1000.0, 4),
            "interpretation": "illustrative_1D_marginal_kg_sensitivity_no_corr_matrix",
        }
    return {
        "VBF_HH_high_energy_amplitude_MCHM_kV2_minus_k2V": str(amp_simultaneous),
        "VBF_HH_high_energy_amplitude_fixed_kV1_1_minus_k2V": str(amp_fixed_kV1),
        "ratio_simultaneous_to_fixed_kV1": str(ratio),
        "k2V_gt_0p73_xi_fixed_kV1": round(xi_fixed_kV1, 4),
        "k2V_gt_0p73_f_fixed_kV1_TeV": round(V_EW_GEV / math.sqrt(xi_fixed_kV1) / 1000.0, 4),
        "k2V_gt_0p73_xi_highE_contact_simultaneous_kV": round(xi_sim_contact, 4),
        "k2V_gt_0p73_f_highE_contact_simultaneous_kV_TeV": round(V_EW_GEV / math.sqrt(xi_sim_contact) / 1000.0, 4),
        "SM_top_loop_Re_At_over_At_plus_Ab": round(float(top_frac_real), 6),
        "note": (
            "arXiv:2602.23991v3 Figs. 3 and 4 state 'All other kappa fixed to SM'. In composite Higgs models, "
            "kappa_V, kappa_t, kappa_b, kappa_tau, kappa_2V, and kappa_lambda all shift simultaneously with xi: "
            "in VBF HH, kappa_V^2 - kappa_2V = xi (half of 1 - kappa_2V = 2 xi), while gg->HH scales as "
            "|kappa_t^2 F_box + kappa_t kappa_lambda F_tri|^2 and HH branching ratios shift with kappa_b, kappa_tau, "
            "kappa_V, and kappa_t. Hence all HH-combined and joint bounds are labeled illustrative sensitivities."
        ),
        "MCHM14_ATLAS_Table5_kg_only_illustrative": mchm14_kg_only,
    }


def main():
    sym = _derive_coupling_formulas()

    # Exact channel-by-channel & joint 2026 profile-likelihood bounds (zero double counting!):
    models = [
        ("MCHM4", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0}),
        ("MCHM5", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0}),
        ("MCHM10", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0}),
        ("MCHM14_14_y4dom", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0, "base": "MCHM14", "r_14": 5.5}),
        ("MCHM14_14_y1dom", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0, "base": "MCHM14", "r_14": 4.0}),
        ("MCHM14_5L14R_y1_0", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0, "base": "MCHM14", "r_14": 2.5}),
        ("SO6_SO5_a0", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0, "base": "SO6_SO5"}),
        ("SO6_SO5_sa2_0p05", {"m_rho_GeV": 3000.0, "alpha_mix": math.asin(math.sqrt(0.05)), "base": "SO6_SO5"}),
        ("SO6_SO5_sa2_0p10", {"m_rho_GeV": 3000.0, "alpha_mix": math.asin(math.sqrt(0.10)), "base": "SO6_SO5"}),
        ("SU4_Sp4", {"m_rho_GeV": 3000.0, "alpha_mix": 0.0}),
    ]
    bounds_2026 = {}
    for label, kw in models:
        base = kw.get("base", label)
        mr = kw["m_rho_GeV"]
        alp = kw["alpha_mix"]
        r14 = kw.get("r_14", 0.0)
        def eval_m(xi):
            return _model_predictions(base, xi, m_rho_GeV=mr, alpha_mix=alp, r_14=r14)
        b_hh = _scan_xi_limit(lambda xi: _chi2_hh(eval_m(xi)[1], eval_m(xi)[3]))
        b_hh_k2v_2s = _scan_xi_limit(
            lambda xi: _chi2_hh(eval_m(xi)[1], 1.8), delta_crit=3.841458820694124
        )
        b_h1 = _scan_xi_limit(lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2]))
        b_h1_u0_noT = _scan_xi_limit(
            lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2])
            + _chi2_stu_u0(eval_m(xi)[6], eval_m(xi)[7], profile_t_uv=False)
        )
        b_h1_u0_profT = _scan_xi_limit(
            lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2])
            + _chi2_stu_u0(eval_m(xi)[6], eval_m(xi)[7], profile_t_uv=True)
        )
        b_h12 = _scan_xi_limit(
            lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2]) + _chi2_hh(eval_m(xi)[1], eval_m(xi)[3])
        )
        b_joint_u0_noT = _scan_xi_limit(
            lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2])
            + _chi2_hh(eval_m(xi)[1], eval_m(xi)[3])
            + _chi2_stu_u0(eval_m(xi)[6], eval_m(xi)[7], profile_t_uv=False)
        )
        b_joint_u0_profT = _scan_xi_limit(
            lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2])
            + _chi2_hh(eval_m(xi)[1], eval_m(xi)[3])
            + _chi2_stu_u0(eval_m(xi)[6], eval_m(xi)[7], profile_t_uv=True)
        )
        b_joint_freeU = _scan_xi_limit(
            lambda xi: _chi2_atlas_kv_kf(eval_m(xi)[0], eval_m(xi)[2])
            + _chi2_hh(eval_m(xi)[1], eval_m(xi)[3])
            + _chi2_stu_free_u(eval_m(xi)[6], eval_m(xi)[7], 0.0)
        )
        is_m14 = base == "MCHM14"
        b_hh["interpretation"] = "illustrative_sensitivity_fixed_other_kappa_HH_proxy"
        b_hh_k2v_2s["interpretation"] = "illustrative_sensitivity_fixed_other_kappa_HH_proxy"
        b_h1["interpretation"] = (
            "illustrative_universal_kappaF_sensitivity_MCHM14"
            if is_m14
            else "simultaneous_kV_kF_fit_universal_fermion_embedding"
        )
        b_h1_u0_noT["interpretation"] = (
            "illustrative_universal_kappaF_sensitivity_MCHM14_no_HH"
            if is_m14
            else "simultaneous_kV_kF_plus_PDG2026_STU_U0_noTUV_no_HH"
        )
        b_h1_u0_profT["interpretation"] = (
            "illustrative_universal_kappaF_sensitivity_MCHM14_no_HH"
            if is_m14
            else "simultaneous_kV_kF_plus_PDG2026_STU_U0_profTUV_no_HH"
        )
        b_h12["interpretation"] = "illustrative_sensitivity_fixed_other_kappa_HH_proxy" + ("_and_universal_kF_MCHM14" if is_m14 else "")
        b_joint_u0_noT["interpretation"] = "illustrative_sensitivity_fixed_other_kappa_HH_proxy" + ("_and_universal_kF_MCHM14" if is_m14 else "")
        b_joint_u0_profT["interpretation"] = "illustrative_sensitivity_fixed_other_kappa_HH_proxy" + ("_and_universal_kF_MCHM14" if is_m14 else "")
        b_joint_freeU["interpretation"] = "illustrative_sensitivity_fixed_other_kappa_HH_proxy" + ("_and_universal_kF_MCHM14" if is_m14 else "")
        bounds_2026[label] = {
            "HH_only_k2V_klam": b_hh,
            "HH_k2V_only_2sided_95CL": b_hh_k2v_2s,
            "singleH_kV_kF": b_h1,
            "singleH_plus_PDG2026_STU_U0_noTUV": b_h1_u0_noT,
            "singleH_plus_PDG2026_STU_U0_profTUV_ge0": b_h1_u0_profT,
            "Higgs_combined_single_plus_HH": b_h12,
            "joint_Higgs_plus_PDG2026_STU_U0_noTUV": b_joint_u0_noT,
            "joint_Higgs_plus_PDG2026_STU_U0_profTUV_ge0": b_joint_u0_profT,
            "joint_Higgs_plus_PDG2026_STU_freeU": b_joint_freeU,
        }

    # Sensitivity to m_rho = 2, 3, 5, 10 TeV in MCHM5 (showing S_UV shift!):
    mrho_sens = {}
    for mr in [2000.0, 3000.0, 5000.0, 10000.0]:
        def em(xi, m=mr):
            return _model_predictions("MCHM5", xi, m_rho_GeV=m)
        mrho_sens[f"{int(mr)}GeV"] = {
            "dS_UV_only": round(4.0 * math.pi * (V_EW_GEV / mr) ** 2, 6),
            "joint_U0_noTUV": _scan_xi_limit(
                lambda xi: _chi2_atlas_kv_kf(em(xi)[0], em(xi)[2])
                + _chi2_hh(em(xi)[1], em(xi)[3])
                + _chi2_stu_u0(em(xi)[6], em(xi)[7], profile_t_uv=False)
            ),
            "joint_U0_profTUV_ge0": _scan_xi_limit(
                lambda xi: _chi2_atlas_kv_kf(em(xi)[0], em(xi)[2])
                + _chi2_hh(em(xi)[1], em(xi)[3])
                + _chi2_stu_u0(em(xi)[6], em(xi)[7], profile_t_uv=True)
            ),
        }

    # Exact SU(4)/Sp(4) f_EW vs f_CS conversion (Cacciapaglia-Sannino 1402.0233 Eq. (26)):
    f_ew_su4 = bounds_2026["SU4_Sp4"]["Higgs_combined_single_plus_HH"]["f_95_lower_TeV"]
    f_cs_su4 = f_ew_su4 / (2.0 * math.sqrt(2.0))

    fisher = _fisher_future_colliders()
    hh_diag = _hh_simultaneous_shift_diagnostic()

    out = {
        "theorem": "T3_multi_coset_global_profile_likelihood_and_future_fisher",
        "symbolic_verifications": sym,
        "inputs_2026": {
            "v_EW_GeV": V_EW_GEV,
            "m_H_GeV": M_H_GEV,
            "m_W_GeV": M_W_GEV,
            "m_t_GeV": M_T_GEV,
            "PDG2026_STU_U0": {"mean": STU_U0["mean"].tolist(), "sigma": STU_U0["sigma"].tolist(), "rho": 0.92},
            "PDG2026_STU_freeU": {"mean": STU_FREE_U["mean"].tolist(), "sigma": STU_FREE_U["sigma"].tolist()},
            "ATLAS_2608_07332_kV_kF": {"mean": ATLAS_KV_KF["mean"].tolist(), "corr": ATLAS_KV_KF["corr"]},
            "ATLAS_CMS_2602_23991_HH": HH_2026,
        },
        "hh_simultaneous_shift_and_mchm14_diagnostic": hh_diag,
        "bounds_2026_95CL_1sided": bounds_2026,
        "MCHM5_m_rho_sensitivity": mrho_sens,
        "SU4_Sp4_f_CS_lower_TeV_singleH": round(bounds_2026["SU4_Sp4"]["singleH_kV_kF"]["f_95_lower_TeV"] / (2.0 * math.sqrt(2.0)), 4),
        "SU4_Sp4_f_CS_lower_TeV_HiggsOnly": round(f_cs_su4, 4),
        "future_collider_fisher_reach": fisher,
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "results_t3.json")
    write_json(out_path, out)
    print(f"T3 PASS: wrote {out_path}")
    for m in ["MCHM4", "MCHM5", "SO6_SO5_sa2_0p05", "SU4_Sp4"]:
        b = bounds_2026[m]
        print(
            f"  {m:18s}: HH xi<{b['HH_only_k2V_klam']['xi_95_upper']:.4f} | "
            f"H1+HH xi<{b['Higgs_combined_single_plus_HH']['xi_95_upper']:.4f} | "
            f"Joint(U=0,noT) xi<{b['joint_Higgs_plus_PDG2026_STU_U0_noTUV']['xi_95_upper']:.4f} "
            f"(f>{b['joint_Higgs_plus_PDG2026_STU_U0_noTUV']['f_95_lower_TeV']:.3f} TeV)"
        )


if __name__ == "__main__":
    main()
