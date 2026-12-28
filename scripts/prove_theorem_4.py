# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Theorem 4: Partial Compositeness (g_*, f) Exclusion Wedge — Combining CMS 2026
Run 2+3 Dilepton (W, Y), Higgs Couplings, Oblique S, Direct VLQ Top Partners,
and Flavor/EDM Bounds (Anarchic vs MFV/U(3) vs Emergent IR Symmetry) (PC-169).

Key scaling orthogonality in the (g_*, f) plane (m_* = g_* f, xi = v^2/f^2):
  1. Higgs couplings (kappa_V, kappa_2V) & IR S:   propto v^2 / f^2            (g_*^0 f^{-2})
  2. Direct VLQ top partner & vector rho (m_*):    m_* = g_* f > m_min         (g_*^{+1} f^{+1})
  3. Oblique UV S-parameter (SILH):                S_UV = 4 pi v^2 / (g_* f)^2 (g_*^{-2} f^{-2})
  4. CMS 2610.04782 Run 2+3 dilepton (W, Y):       W = c_2W g^2 m_W^2/(g_*^4 f^2) (g_*^{-4} f^{-2})
  5. Anarchic PC Delta F = 2 (epsilon_K, C_4):     m_* = g_* f > 12.9 TeV      (g_*^{+1} f^{+1})
  6. Anarchic PC dipoles (d_e, mu->e gamma, d_n):  f > const (1-loop NDA!)     (g_*^0 f^{-2})
  7. NDA strong-coupling perturbativity ceiling:   g_* <= 4 pi

Demonstrates quantitatively why anarchic PC pushes tuning Delta = f^2/v^2 > 5e5
(ruled out for natural TeV-scale EWSB by JILA HfF+ 2023 d_e and MEG II 2025 mu->e gamma),
while MFV/U(3) and emergent IR flavor symmetry (Agashe-Ricci-Sundrum 2025, arXiv:2507.05332)
preserve a testable multi-TeV wedge squeezed between CMS (W, Y) at low g_* and
direct resonances / Higgs couplings at high g_*.
"""

import math
import os

import numpy as np

from common_pc169 import arb_str, ball_pi, ball_sqrt, make_ball, write_json

V_EW_GEV = 246.21965079413738
M_W_GEV = 80.3625
G_WEAK = 2.0 * M_W_GEV / V_EW_GEV          # 0.65277
M_Z_GEV = 91.1876
S_W2 = 1.0 - (M_W_GEV / M_Z_GEV) ** 2
G_PRIME = G_WEAK * math.sqrt(S_W2 / (1.0 - S_W2))  # 0.3574


def _trunc_norm_95_upper(mu, sig):
    """Exact 95% Bayesian upper credible limit with flat prior on x >= 0 for N(mu, sig^2)."""
    phi = lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    p0 = phi(-mu / sig)
    target = p0 + 0.95 * (1.0 - p0)
    lo, hi = 0.0, max(0.0, mu) + 10.0 * sig
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if phi((mid - mu) / sig) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _cms_2610_04782_audit():
    """Cross-check CMS Run 2+3 arXiv:2610.04782v1 Eq. (2), Table 2, Fig. 6-7, and Table 3."""
    mW_TeV = M_W_GEV / 1000.0
    # Table 2 (p. 13) 1D dilepton-only 68% CL:
    #   W(Y=0): [-1.2, 0.7]e-4 -> approx (-0.25 +/- 0.95)e-4
    #   Y(W=0): [-2.4, 1.0]e-4 -> approx (-0.70 +/- 1.70)e-4
    w95_dilep = _trunc_norm_95_upper(-0.25e-4, 0.95e-4)
    y95_dilep = _trunc_norm_95_upper(-0.70e-4, 1.70e-4)
    # Run 2 W->lv constraint cited in Sec. 1 & Fig. 6: W = (-1.2 +0.5/-0.6)e-4 (~ -1.2 +/- 0.55 e-4).
    iv = 1.0 / (0.95e-4) ** 2 + 1.0 / (0.55e-4) ** 2
    sig_w_comb = 1.0 / math.sqrt(iv)
    mu_w_comb = (-0.25e-4 / (0.95e-4) ** 2 + (-1.2e-4) / (0.55e-4) ** 2) * sig_w_comb ** 2
    w95_comb = _trunc_norm_95_upper(mu_w_comb, sig_w_comb)

    # Table 3 (p. 15) 95% Bayesian credible lower bounds on m_* g_* [TeV]:
    table3 = [
        {"scenario": "Y-universal", "c2W": 0.0, "c2B": 1.0, "printed_TeV": 1.2},
        {"scenario": "Little Higgs", "c2W": 1.0, "c2B": 0.0, "printed_TeV": 7.0},
        {"scenario": "Custodial Little Higgs", "c2W": 1.0, "c2B": 1.0, "printed_TeV": 7.2},
        {"scenario": "Holographic composite Higgs", "c2W": 1.9, "c2B": 3.8, "printed_TeV": 10.1},
    ]
    rows = []
    for row in table3:
        a = row["c2W"] * G_WEAK ** 2 * mW_TeV ** 2
        b = row["c2B"] * G_PRIME ** 2 * mW_TeV ** 2
        # Check Fig. 7 2D boundary line W/7.8e-5 + Y/7.6e-4 = 1:
        L_fig7 = math.sqrt(a / 7.8e-5 + b / 7.6e-4)
        # Check implied 1D W_95 or Y_95 from printed Table 3 bound:
        implied_W95 = a / (row["printed_TeV"] ** 2)
        implied_Y95 = b / (row["printed_TeV"] ** 2)
        # Independent 1D dilepton-only estimate (without W->lv):
        iv_d = (a / 0.95e-4) ** 2 + (b / 1.70e-4) ** 2
        sv_d = 1.0 / math.sqrt(iv_d)
        mv_d = (a * (-0.25e-4) / 0.95e-4 ** 2 + b * (-0.70e-4) / 1.70e-4 ** 2) * sv_d ** 2
        L_dilep_only = 1.0 / math.sqrt(_trunc_norm_95_upper(mv_d, sv_d))
        rows.append({
            **row,
            "fig7_2D_line_TeV": round(L_fig7, 3),
            "ratio_printed_to_fig7": round(row["printed_TeV"] / L_fig7, 4),
            "dilepton_only_1D_TeV": round(L_dilep_only, 3),
            "implied_W95": float(f"{implied_W95:.4e}"),
            "implied_Y95": float(f"{implied_Y95:.4e}"),
        })

    # Verify Eq. (4) and Eq. (5) Z' total width coefficients (HVS Y-universal & Custodial LH):
    # Sum over 3 generations of SM Weyl fermions:
    #   Q(3,2,1/6), u^c(3,1,-2/3), d^c(3,1,1/3), L(1,2,-1/2), e^c(1,1,1)
    sum_Y2 = 3 * (6 * (1 / 6) ** 2 + 3 * (-2 / 3) ** 2 + 3 * (1 / 3) ** 2 + 2 * (-1 / 2) ** 2 + 1 * (1) ** 2)
    sum_T32 = 3 * (3 * 2 * 0.25 + 1 * 2 * 0.25)  # 6
    # Gamma(Z' -> psi psi_bar) / m_* = (1 / (24 pi)) * (g_f^2) * sum_Q2
    coeff_Y = sum_Y2 / 24.0   # 10 / 24 = 5 / 12 -> 5 g'^4 / (12 pi g_*^2) !
    coeff_W = sum_T32 / 24.0  # 6 / 24 = 3 / 12  -> 3 g^4 / (12 pi g_*^2) !
    assert abs(coeff_Y - 5.0 / 12.0) < 1e-15
    assert abs(coeff_W - 3.0 / 12.0) < 1e-15

    return {
        "dilepton_only_W95_1D": float(f"{w95_dilep:.4e}"),
        "dilepton_only_Y95_1D": float(f"{y95_dilep:.4e}"),
        "combined_W_with_Wlv_mu": float(f"{mu_w_comb:.4e}"),
        "combined_W_with_Wlv_sig": float(f"{sig_w_comb:.4e}"),
        "combined_W95_1D_trunc": float(f"{w95_comb:.4e}"),
        "combined_LH_mstar_gstar_TeV": round(G_WEAK * mW_TeV / math.sqrt(w95_comb), 3),
        "table3_cross_check": rows,
        "width_eq4_eq5_verified": {
            "sum_Y2_3gen": round(sum_Y2, 12),
            "sum_T32_3gen": round(sum_T32, 12),
            "coeff_gprime4_over_pi_gstar2": "5/12",
            "coeff_g4_over_pi_gstar2": "3/12 (= 1/4)",
        },
        "note_positivity_tension": (
            "CMS Fig. 6 best fit (W, Y) ~ (-1.9e-4, +8.9e-4) sits at W < 0 due to a 2.0-sigma "
            "pull (driven by one 5.2 TeV dielectron event in 2022 data); universal heavy-vector "
            "spectral positivity requires W >= 0 and Y >= 0, which Fig. 7 and Table 3 enforce."
        ),
    }


def _flavor_edm_bounds_80dps(f_higgs):
    """Certify 2012 (Keren-Zur 1205.5803 Table 1) vs 2025-2026 flavor/EDM lower bounds on f and m_*."""
    pi_b = ball_pi()
    lam_ref = make_ball("10")  # Lambda = 4 pi m_rho / g_rho = 4 pi f = 10 TeV in 1205.5803 Table 1
    f_ref = lam_ref / (make_ball("4") * pi_b)  # 0.79577 TeV

    # Dipole operators scale as c / Lambda^2 = c / (16 pi^2 f^2) -> f_min = f_ref / sqrt(c_max).
    # 1. Electron EDM:
    #    2012 baseline (Regan et al. 2002, PRL 88, 071805): |d_e| < 1.6e-27 e cm -> Im(c) < 8e-3 (Table 1)
    #    2023 update (JILA HfF+ arXiv:2212.11841v3, Science 381, 46): |d_e| < 4.1e-30 e cm
    de_ratio = make_ball("1.6e-27") / make_ball("4.1e-30")
    f_de_2012 = f_ref / ball_sqrt(make_ball("8e-3"))
    f_de_2026 = f_de_2012 * ball_sqrt(de_ratio)

    # 2. mu -> e gamma:
    #    2012 baseline (MEG 2011, PRL 107, 171801): BR < 2.4e-12 -> Re(c) < 4e-3 (Table 1)
    #    2025 update (MEG II arXiv:2504.15711): BR < 1.5e-13
    #    Since BR propto |c|^2 / f^4, f_min propto BR_max^{-1/4}!
    meg_ratio = make_ball("2.4e-12") / make_ball("1.5e-13")
    f_meg_2012 = f_ref / ball_sqrt(make_ball("4e-3"))
    f_meg_2026 = f_meg_2012 * ball_sqrt(ball_sqrt(meg_ratio))

    # 3. Neutron EDM (1205.5803 Table 1: chromo-EDM d sigma g_s G d has Im(c) < 4e-2;
    #    electromagnetic d sigma e F d has slightly tighter Im(c) < 3e-2).
    #    2006 Baker et al. baseline: |d_n| < 2.9e-26 e cm; 2020 PSI nEDM (arXiv:2001.11966): < 1.8e-26 e cm.
    dn_ratio = make_ball("2.9e-26") / make_ball("1.8e-26")
    f_dn_2012 = f_ref / ball_sqrt(make_ball("4e-2"))
    f_dn_2026 = f_dn_2012 * ball_sqrt(dn_ratio)
    f_dn_em_2012 = f_ref / ball_sqrt(make_ball("3e-2"))
    f_dn_em_2026 = f_dn_em_2012 * ball_sqrt(dn_ratio)

    # 4. Kaon mixing epsilon_K (C_4 operator (s_R d_L)(s_L d_R), Im(c)*(4pi/g_rho)^2 < 0.6 at Lambda=10 TeV):
    #    Since m_rho = g_rho f = (g_rho / (4 pi)) Lambda, this bounds m_* = m_rho > 10 / sqrt(0.6) TeV (all g_*)!
    mstar_epsK = lam_ref / ball_sqrt(make_ball("0.6"))

    # 5. Emergent IR flavor symmetry (Agashe-Ricci-Sundrum 2025, arXiv:2507.05332v1, Appendix C Eqs. (C1)-(C5)):
    #    All bounds carry explicit mixing (eps_t, eps_u, eps_d <= 1) and custodial assumptions:
    #      (C2) up-quark dijet:         m_* / (g_* eps_u^2) >= 4.8-7.8 TeV  (Run 3 proj.: 8.2-13 TeV)
    #      (C3) down-quark dijet:       m_* / (g_* eps_d^2) >= 3.0-3.6 TeV  (Run 3 proj.: 5.1-5.8 TeV)
    #      (C4) B_s -> mu^+ mu^- (no cust.): m_* >= (6.5-8.3) / eps_t TeV
    #      (C5) B_d mixing (custodial):      m_* >= 6.6 / (g_* eps_t^2) TeV
    #    (Note: footnote 14 notes s-channel spin-1 gives destructive interference, i.e. 4.8 TeV in (C2);
    #     Appendix C text states Fig. 3 conservatively uses the stronger side of each interval: 7.8 TeV, 8.3 TeV.)
    mstar_c5_coeff = make_ball("6.6")

    # Minimal EW fine-tuning Delta_EW = f^2 / v^2:
    v_TeV = make_ball(f"{V_EW_GEV / 1000.0:.14f}")
    delta_ew_de_2026 = (f_de_2026 / v_TeV) ** 2
    delta_ew_meg_2026 = (f_meg_2026 / v_TeV) ** 2
    # Ratio Delta_flavor / Delta_EW(MCHM5 Higgs single-H from T3):
    f_ew_higgs = make_ball(f"{f_higgs:.6f}")
    delta_ew_lhc = (f_ew_higgs / v_TeV) ** 2
    # Exact flavor-only tuning at g_* = 4 and g_* = 3 for ARS (2507.05332v1) Appendix C regimes:
    def _mstar_mfv_cust(gs_f, cu_f=7.8):
        eu = min(1.0, (6.6 / (cu_f * gs_f * gs_f)) ** 0.25)
        return max(cu_f * gs_f * eu * eu, 6.6 / (gs_f * eu * eu)), eu
    def _mstar_mfv_nocust(gs_f, cu_f=7.8, cbs_f=8.3):
        eu = min(1.0, (cbs_f / (cu_f * gs_f)) ** (1.0 / 3.0))
        return max(cu_f * gs_f * eu * eu, cbs_f / eu), eu

    ars_tuning = {}
    for gs_f in (3.0, 4.0):
        ms_mc_hi, eu_mc_hi = _mstar_mfv_cust(gs_f, 7.8)
        ms_mc_lo, eu_mc_lo = _mstar_mfv_cust(gs_f, 4.8)
        ms_mn_hi, eu_mn_hi = _mstar_mfv_nocust(gs_f, 7.8, 8.3)
        ms_mn_lo, eu_mn_lo = _mstar_mfv_nocust(gs_f, 4.8, 6.5)
        ms_pc = 6.6 / gs_f  # Partial RH univ., eps_t = 1, custodial (C5)
        ms_pn_hi = 8.3      # Partial RH univ., eps_t = 1, non-custodial (C4)
        ms_pn_lo = 6.5
        v_f = V_EW_GEV / 1000.0
        ars_tuning[f"gstar_{int(gs_f)}"] = {
            "partial_RH_custodial_C5_epst1": {
                "mstar_TeV": round(ms_pc, 4), "f_TeV": round(ms_pc / gs_f, 4),
                "Delta_flavor_only": round((ms_pc / (gs_f * v_f)) ** 2, 3),
                "eps_t": 1.0,
            },
            "partial_RH_noncustodial_C4_epst1_hi8p3": {
                "mstar_TeV": round(ms_pn_hi, 4), "f_TeV": round(ms_pn_hi / gs_f, 4),
                "Delta_flavor_only": round((ms_pn_hi / (gs_f * v_f)) ** 2, 3),
                "eps_t": 1.0,
            },
            "partial_RH_noncustodial_C4_epst1_lo6p5": {
                "mstar_TeV": round(ms_pn_lo, 4), "f_TeV": round(ms_pn_lo / gs_f, 4),
                "Delta_flavor_only": round((ms_pn_lo / (gs_f * v_f)) ** 2, 3),
                "eps_t": 1.0,
            },
            "MFV_custodial_C2_C5_cu7p8": {
                "mstar_TeV": round(ms_mc_hi, 4), "f_TeV": round(ms_mc_hi / gs_f, 4),
                "Delta_flavor_only": round((ms_mc_hi / (gs_f * v_f)) ** 2, 3),
                "eps_t_eq_eps_u_opt": round(eu_mc_hi, 4),
            },
            "MFV_custodial_C2_C5_cu4p8_destructive": {
                "mstar_TeV": round(ms_mc_lo, 4), "f_TeV": round(ms_mc_lo / gs_f, 4),
                "Delta_flavor_only": round((ms_mc_lo / (gs_f * v_f)) ** 2, 3),
                "eps_t_eq_eps_u_opt": round(eu_mc_lo, 4),
            },
            "MFV_noncustodial_C2_C4_cu7p8_cbs8p3": {
                "mstar_TeV": round(ms_mn_hi, 4), "f_TeV": round(ms_mn_hi / gs_f, 4),
                "Delta_flavor_only": round((ms_mn_hi / (gs_f * v_f)) ** 2, 3),
                "eps_t_eq_eps_u_opt": round(eu_mn_hi, 4),
            },
            "MFV_noncustodial_C2_C4_cu4p8_cbs6p5": {
                "mstar_TeV": round(ms_mn_lo, 4), "f_TeV": round(ms_mn_lo / gs_f, 4),
                "Delta_flavor_only": round((ms_mn_lo / (gs_f * v_f)) ** 2, 3),
                "eps_t_eq_eps_u_opt": round(eu_mn_lo, 4),
            },
        }

    # Explicit verification of ARS (2507.05332v1) Appendix C benchmarks (C6) & (C7) + lepton (C10)-(C11):
    # (C6): m_* = 10 TeV, g_* = 3, eps_u = eps_t = 0.7, eps_d = 0.8, eps_e <= 0.4
    c6 = {"m_star": 10.0, "g_star": 3.0, "eps_u": 0.7, "eps_t": 0.7, "eps_d": 0.8, "eps_e": 0.4}
    # (C7): m_* = 5 TeV, g_* = 3, eps_t = 1.0, eps_u = 0.4, eps_d = 0.7
    c7 = {"m_star": 5.0, "g_star": 3.0, "eps_u": 0.4, "eps_t": 1.0, "eps_d": 0.7}
    bench_check = {
        "C6_MFV_benchmark": {
            "C2_mstar_over_gstar_epsu2_TeV": round(c6["m_star"] / (c6["g_star"] * c6["eps_u"] ** 2), 3),
            "C3_mstar_over_gstar_epsd2_TeV": round(c6["m_star"] / (c6["g_star"] * c6["eps_d"] ** 2), 3),
            "C4_mstar_times_epst_TeV": round(c6["m_star"] * c6["eps_t"], 3),
            "C5_mstar_times_gstar_epst2_TeV": round(c6["m_star"] * c6["g_star"] * c6["eps_t"] ** 2, 3),
            "C10_8_gstar_epse_TeV": round(8.0 * c6["g_star"] * c6["eps_e"], 3),
            "C11_g2_eu2_ee2_over_m2_TeV_m2": float(
                f"{(c6['g_star']*c6['eps_u']*c6['eps_e']/c6['m_star'])**2:.4e}"
            ),
        },
        "C7_partial_univ_benchmark": {
            "C2_mstar_over_gstar_epsu2_TeV": round(c7["m_star"] / (c7["g_star"] * c7["eps_u"] ** 2), 3),
            "C3_mstar_over_gstar_epsd2_TeV": round(c7["m_star"] / (c7["g_star"] * c7["eps_d"] ** 2), 3),
            "C5_mstar_times_gstar_epst2_TeV": round(c7["m_star"] * c7["g_star"] * c7["eps_t"] ** 2, 3),
        },
    }

    return {
        "f_ref_TeV_for_Lambda_10TeV": arb_str(f_ref, 12),
        "anarchic_d_e_2012_f_TeV": arb_str(f_de_2012, 10),
        "anarchic_d_e_2026_f_TeV": arb_str(f_de_2026, 10),
        "d_e_tightening_factor_in_f": arb_str(ball_sqrt(de_ratio), 10),
        "anarchic_mu_egam_2012_f_TeV": arb_str(f_meg_2012, 10),
        "anarchic_mu_egam_2026_f_TeV": arb_str(f_meg_2026, 10),
        "mu_egam_tightening_factor_in_f": arb_str(ball_sqrt(ball_sqrt(meg_ratio)), 10),
        "anarchic_d_n_chromoEDM_2012_f_TeV": arb_str(f_dn_2012, 10),
        "anarchic_d_n_chromoEDM_2026_f_TeV": arb_str(f_dn_2026, 10),
        "anarchic_d_n_emEDM_2012_f_TeV": arb_str(f_dn_em_2012, 10),
        "anarchic_d_n_emEDM_2026_f_TeV": arb_str(f_dn_em_2026, 10),
        "anarchic_epsK_mstar_TeV": arb_str(mstar_epsK, 10),
        "ARS_2507_05332_AppendixC_inputs": {
            "C2_dijet_uR_TeV_range": [4.8, 7.8],
            "C2_dijet_uR_Run3_proj_TeV_range": [8.2, 13.0],
            "C3_dijet_dR_TeV_range": [3.0, 3.6],
            "C3_dijet_dR_Run3_proj_TeV_range": [5.1, 5.8],
            "C4_Bs_mumu_noncustodial_TeV_range": [6.5, 8.3],
            "C5_Bd_mixing_custodial_coeff_TeV": arb_str(mstar_c5_coeff, 10),
            "C5_formula": "m_* >= 6.6 TeV / (g_* * eps_t^2)",
            "C10_lepton_Z_formula": "m_* >= 8 * g_* * eps_e TeV",
            "C11_dilepton_DY_bound_TeV_m2": 4.0e-3,
            "benchmark_checks": bench_check,
        },
        "tuning_Delta_f2_over_v2": {
            "LHC_2026_MCHM5_singleH_only": arb_str(delta_ew_lhc, 10),
            "anarchic_d_e_2026": arb_str(delta_ew_de_2026, 10),
            "anarchic_mu_egam_2026": arb_str(delta_ew_meg_2026, 10),
            "ratio_anarchic_de_to_LHC_singleH": arb_str(delta_ew_de_2026 / delta_ew_lhc, 10),
            "ratio_anarchic_meg_to_LHC_singleH": arb_str(delta_ew_meg_2026 / delta_ew_lhc, 10),
            "ARS_2507_05332_AppendixC_flavor_only": ars_tuning,
        },
    }


def _gstar_f_wedge_analysis(flavor_dict, cms_dict, f_higgs_single, f_higgs_hh_proxy):
    """Map exact lower bounds f_min(g_*) across g_* in [1, 4 pi] with explicit mixing & custodial assumptions.

    Higgs cut qualification:
      - Primary cut uses standalone ATLAS Run 2 simultaneous (kappa_V, kappa_F) fit
        (arXiv:2608.07332v1 Fig. 6, MCHM5: f > 0.8943 TeV), free of the fixed-other-kappa HH proxy.
      - Sensitivity to the illustrative single-H + HH proxy (MCHM5: f > 0.9411 TeV) is reported alongside.

    CMS (W, Y) universal benchmark (arXiv:2610.04782v1 Table 3, p. 16):
      - Primary composite-Higgs wedge uses **Holographic composite Higgs** with equal bulk
        gauge couplings (c_2W = 1.9, c_2B = 3.8): m_* g_* >= 10.1 TeV.
      - Custodial Little Higgs (c_2W = 1, c_2B = 1: m_* g_* >= 7.2 TeV) is reported alongside
        as a lower O(1)-coefficient comparison benchmark.

    Flavor/dijet regimes from arXiv:2507.05332v1 Appendix C (Eqs. (C1)-(C5)):
      - Universal_only: Higgs single-H + CMS HCH (10.1 TeV) [CLH 7.2 TeV comparison] + PDG 2026 S_UV + ATLAS VLQ.
      - Partial_RH_custodial: App. B partial RH up-univ., eps_t = 1, custodial (C5: m_* >= 6.6/g_*);
        eps_u, eps_d must independently satisfy dijet (C2), (C3).
      - Partial_RH_noncustodial: App. B partial RH up-univ., eps_t = 1, no custodial (C4: m_* >= 8.3 [or 6.5]).
      - MFV_custodial: full RH up-univ., eps_t = eps_u optimized over (0, 1], custodial (C2 + C5),
        c_u = 7.8 TeV [destructive c_u = 4.8 TeV].
      - MFV_noncustodial: full RH up-univ., eps_t = eps_u optimized over (0, 1], no custodial (C2 + C4),
        (c_u, c_bs) = (7.8, 8.3) TeV [lower (4.8, 6.5) TeV].
      - Anarchic_PC_2026: 1205.5803v2 Table 1 rescaled to JILA 2023 d_e, MEG II 2025 mu->e gamma,
        PSI 2020 d_n, epsilon_K (C_4), O(1) anarchic coefficients & minimal lepton assumption Eq. (2.12).
    """
    mstar_gstar_clh = 7.2
    mstar_gstar_hch = 10.1
    # Oblique S_UV <= 0.045 (PDG 2026 Eq. (10.91a) S<=0.045 for S>=0, T=U=0):
    mstar_suv = math.sqrt(4.0 * math.pi / 0.045) * (V_EW_GEV / 1000.0)
    # Direct ATLAS 2408.08789v2 singlet VLQ top partner (kappa=0.5): m_T >= 2.1 TeV
    mstar_vlq = 2.1

    f_de_2026 = float(flavor_dict["anarchic_d_e_2026_f_TeV"]["mid"])
    f_meg_2026 = float(flavor_dict["anarchic_mu_egam_2026_f_TeV"]["mid"])
    mstar_epsk = float(flavor_dict["anarchic_epsK_mstar_TeV"]["mid"])

    def mstar_mfv_cust(gs, cu=7.8):
        eu = min(1.0, (6.6 / (cu * gs * gs)) ** 0.25)
        return max(cu * gs * eu * eu, 6.6 / (gs * eu * eu))

    def mstar_mfv_nocust(gs, cu=7.8, cbs=8.3):
        eu = min(1.0, (cbs / (cu * gs)) ** (1.0 / 3.0))
        return max(cu * gs * eu * eu, cbs / eu)

    def mstar_part_cust(gs):
        return 6.6 / gs

    def mstar_part_nocust(gs, cbs=8.3):
        return cbs

    g_vals = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 4.0 * math.pi]
    table = []
    for gs in g_vals:
        f_cms_clh = mstar_gstar_clh / (gs * gs)
        f_cms_hch = mstar_gstar_hch / (gs * gs)
        f_s = mstar_suv / gs
        f_vlq = mstar_vlq / gs
        f_epsk = mstar_epsk / gs
        f_pc = mstar_part_cust(gs) / gs
        f_pn = mstar_part_nocust(gs, 8.3) / gs
        f_mc = mstar_mfv_cust(gs, 7.8) / gs
        f_mn = mstar_mfv_nocust(gs, 7.8, 8.3) / gs

        f_univ_hch = max(f_higgs_single, f_cms_hch, f_s, f_vlq)
        f_univ_clh = max(f_higgs_single, f_cms_clh, f_s, f_vlq)
        f_pc_tot = max(f_univ_hch, f_pc)
        f_pn_tot = max(f_univ_hch, f_pn)
        f_mc_tot = max(f_univ_hch, f_mc)
        f_mn_tot = max(f_univ_hch, f_mn)
        f_ana_tot = max(f_univ_hch, f_epsk, f_meg_2026, f_de_2026)

        def dom(cands):
            return max(cands.items(), key=lambda kv: kv[1])[0]

        table.append({
            "g_star": round(gs, 4),
            "f_Higgs_singleH_TeV": round(f_higgs_single, 3),
            "f_CMS_HCH_TeV": round(f_cms_hch, 3),
            "f_CMS_CLH_TeV": round(f_cms_clh, 3),
            "f_S_UV_TeV": round(f_s, 3),
            "f_VLQ_TeV": round(f_vlq, 3),
            "f_partial_cust_C5_epst1_TeV": round(f_pc, 3),
            "f_partial_nocust_C4_epst1_TeV": round(f_pn, 3),
            "f_MFV_cust_C2C5_cu7p8_TeV": round(f_mc, 3),
            "f_MFV_nocust_C2C4_hi_TeV": round(f_mn, 3),
            "f_epsK_anarchic_TeV": round(f_epsk, 3),
            "f_min_universal_HCH_TeV": round(f_univ_hch, 3),
            "driver_universal_HCH": dom({"Higgs_singleH": f_higgs_single, "CMS_HCH_WY": f_cms_hch, "S_UV": f_s, "VLQ": f_vlq}),
            "f_min_universal_CLH_TeV": round(f_univ_clh, 3),
            "driver_universal_CLH": dom({"Higgs_singleH": f_higgs_single, "CMS_CLH_WY": f_cms_clh, "S_UV": f_s, "VLQ": f_vlq}),
            "f_min_partial_cust_HCH_TeV": round(f_pc_tot, 3),
            "f_min_partial_nocust_HCH_TeV": round(f_pn_tot, 3),
            "f_min_MFV_cust_HCH_TeV": round(f_mc_tot, 3),
            "f_min_MFV_nocust_HCH_TeV": round(f_mn_tot, 3),
            "f_min_anarchic_TeV": round(f_ana_tot, 3),
            "driver_anarchic": dom({"d_e_JILA": f_de_2026, "mu_egam_MEGII": f_meg_2026, "epsK": f_epsk}),
        })

    # Exact crossover couplings g_* (primary: HCH 10.1 TeV; comparison: CLH 7.2 TeV):
    g_cross_hch_suv = mstar_gstar_hch / mstar_suv
    g_cross_hch_higgs = math.sqrt(mstar_gstar_hch / f_higgs_single)
    g_cross_clh_suv = mstar_gstar_clh / mstar_suv
    g_cross_clh_higgs = math.sqrt(mstar_gstar_clh / f_higgs_single)
    g_cross_suv_higgs = mstar_suv / f_higgs_single
    g_cross_mfv_cust_higgs = math.sqrt(7.8 * 6.6) / f_higgs_single
    g_cross_part_nocust_hi_higgs = 8.3 / f_higgs_single

    # 2D log-log survival fractions inside [g_* in (1, 4 pi), f in (0.25, 10 TeV)]:
    log_g = np.linspace(0.0, math.log(4.0 * math.pi), 2000)
    log_f_lo, log_f_hi = math.log(0.25), math.log(10.0)

    def survival_frac(mode, f_h=f_higgs_single, mg_cms=mstar_gstar_hch):
        ok = 0.0
        for lg in log_g:
            gs = math.exp(lg)
            f_min = max(f_h, mg_cms / (gs * gs), mstar_suv / gs, mstar_vlq / gs)
            if mode == "partial_cust":
                f_min = max(f_min, mstar_part_cust(gs) / gs)
            elif mode == "partial_nocust_lo":
                f_min = max(f_min, mstar_part_nocust(gs, 6.5) / gs)
            elif mode == "partial_nocust_hi":
                f_min = max(f_min, mstar_part_nocust(gs, 8.3) / gs)
            elif mode == "MFV_cust_lo":
                f_min = max(f_min, mstar_mfv_cust(gs, 4.8) / gs)
            elif mode == "MFV_cust_hi":
                f_min = max(f_min, mstar_mfv_cust(gs, 7.8) / gs)
            elif mode == "MFV_nocust_lo":
                f_min = max(f_min, mstar_mfv_nocust(gs, 4.8, 6.5) / gs)
            elif mode == "MFV_nocust_hi":
                f_min = max(f_min, mstar_mfv_nocust(gs, 7.8, 8.3) / gs)
            elif mode == "anarchic":
                f_min = max(f_min, mstar_epsk / gs, f_meg_2026, f_de_2026)
            lf = max(log_f_lo, min(log_f_hi, math.log(f_min)))
            ok += (log_f_hi - lf)
        return (ok / len(log_g)) / (log_f_hi - log_f_lo)

    def _surv_block(mg_cms):
        return {
            "universal_only_singleH": round(survival_frac("universal", f_higgs_single, mg_cms), 6),
            "universal_only_illustrative_HH_proxy": round(survival_frac("universal", f_higgs_hh_proxy, mg_cms), 6),
            "partial_RH_custodial_C5_epst1": round(survival_frac("partial_cust", f_higgs_single, mg_cms), 6),
            "partial_RH_noncustodial_C4_6p5_epst1": round(survival_frac("partial_nocust_lo", f_higgs_single, mg_cms), 6),
            "partial_RH_noncustodial_C4_8p3_epst1": round(survival_frac("partial_nocust_hi", f_higgs_single, mg_cms), 6),
            "MFV_full_RH_custodial_C2_4p8_C5": round(survival_frac("MFV_cust_lo", f_higgs_single, mg_cms), 6),
            "MFV_full_RH_custodial_C2_7p8_C5": round(survival_frac("MFV_cust_hi", f_higgs_single, mg_cms), 6),
            "MFV_full_RH_noncustodial_C2_4p8_C4_6p5": round(survival_frac("MFV_nocust_lo", f_higgs_single, mg_cms), 6),
            "MFV_full_RH_noncustodial_C2_7p8_C4_8p3": round(survival_frac("MFV_nocust_hi", f_higgs_single, mg_cms), 6),
            "anarchic_PC_2026": round(survival_frac("anarchic", f_higgs_single, mg_cms), 6),
        }

    return {
        "mstar_S_UV_TeV": round(mstar_suv, 4),
        "primary_cms_WY_scenario": "Holographic composite Higgs (arXiv:2610.04782v1 Table 3: c_2W=1.9, c_2B=3.8, m_* g_* >= 10.1 TeV)",
        "comparison_cms_WY_scenario": "Custodial Little Higgs (arXiv:2610.04782v1 Table 3: c_2W=1, c_2B=1, m_* g_* >= 7.2 TeV)",
        "mstar_MFV_cust_plateau_cu7p8_TeV": round(math.sqrt(7.8 * 6.6), 4),
        "mstar_MFV_cust_plateau_cu4p8_TeV": round(math.sqrt(4.8 * 6.6), 4),
        "Higgs_cut_qualification": (
            f"Primary Higgs cut uses standalone ATLAS Run 2 simultaneous (kV, kF) fit MCHM5 f > {f_higgs_single:.4f} TeV "
            f"(no fixed-other-kappa HH proxy). Illustrative single-H+HH proxy gives f > {f_higgs_hh_proxy:.4f} TeV."
        ),
        "crossover_g_star": {
            "CMS_HCH_10p1_eq_S_UV": round(g_cross_hch_suv, 4),
            "CMS_HCH_10p1_eq_Higgs_singleH": round(g_cross_hch_higgs, 4),
            "CMS_CLH_7p2_eq_S_UV": round(g_cross_clh_suv, 4),
            "CMS_CLH_7p2_eq_Higgs_singleH": round(g_cross_clh_higgs, 4),
            "S_UV_eq_Higgs_singleH": round(g_cross_suv_higgs, 4),
            "MFV_cust_cu7p8_eq_Higgs_singleH": round(g_cross_mfv_cust_higgs, 4),
            "partial_nocust_C4_8p3_eq_Higgs_singleH": round(g_cross_part_nocust_hi_higgs, 4),
        },
        "survival_fraction_logbox_g1_to_4pi_f0p25_to_10TeV": _surv_block(mstar_gstar_hch),
        "survival_fraction_comparison_CLH_7p2": _surv_block(mstar_gstar_clh),
        "table": table,
    }


def main():
    import json
    t3_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "results_t3.json")
    with open(t3_path, "r", encoding="utf-8") as fh:
        t3 = json.load(fh)
    f_higgs_single = float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["singleH_kV_kF"]["f_95_lower_TeV"])
    f_higgs_hh_proxy = float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["Higgs_combined_single_plus_HH"]["f_95_lower_TeV"])
    cms = _cms_2610_04782_audit()
    flav = _flavor_edm_bounds_80dps(f_higgs_single)
    wedge = _gstar_f_wedge_analysis(flav, cms, f_higgs_single, f_higgs_hh_proxy)

    out = {
        "theorem": "T4_partial_compositeness_gstar_f_exclusion_wedge",
        "f_higgs_MCHM5_singleH_from_T3_TeV": f_higgs_single,
        "f_higgs_MCHM5_HH_proxy_from_T3_TeV": f_higgs_hh_proxy,
        "cms_2610_04782_audit": cms,
        "flavor_edm_bounds_80dps": flav,
        "gstar_f_wedge": wedge,
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "results_t4.json")
    write_json(out_path, out)
    print(f"T4 PASS: wrote {out_path}")
    print(f"  Anarchic d_e(2026) f > {flav['anarchic_d_e_2026_f_TeV']['mid']} TeV, mu->egam(2026) f > {flav['anarchic_mu_egam_2026_f_TeV']['mid']} TeV, eps_K m_* > {flav['anarchic_epsK_mstar_TeV']['mid']} TeV")
    print(f"  Crossovers g_*: HCH(10.1)=S_UV at {wedge['crossover_g_star']['CMS_HCH_10p1_eq_S_UV']}, CLH(7.2)=S_UV at {wedge['crossover_g_star']['CMS_CLH_7p2_eq_S_UV']}, S_UV=Higgs(singleH) at {wedge['crossover_g_star']['S_UV_eq_Higgs_singleH']}")
    print(f"  Log-box survival (HCH 10.1 TeV): {wedge['survival_fraction_logbox_g1_to_4pi_f0p25_to_10TeV']}")
    print(f"  Log-box survival (CLH  7.2 TeV): {wedge['survival_fraction_comparison_CLH_7p2']}")


if __name__ == "__main__":
    main()
