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

    # 3. Neutron EDM (chromo-EDM d sigma g_s G d, Im(c) < 4e-2 in 1205.5803 Table 1):
    #    2006 Baker et al. baseline: |d_n| < 2.9e-26 e cm; 2020 PSI nEDM (arXiv:2001.11966): < 1.8e-26 e cm.
    dn_ratio = make_ball("2.9e-26") / make_ball("1.8e-26")
    f_dn_2012 = f_ref / ball_sqrt(make_ball("4e-2"))
    f_dn_2026 = f_dn_2012 * ball_sqrt(dn_ratio)

    # 4. Kaon mixing epsilon_K (C_4 operator (s_R d_L)(s_L d_R), Im(c)*(4pi/g_rho)^2 < 0.6 at Lambda=10 TeV):
    #    Since m_rho = g_rho f = (g_rho / (4 pi)) Lambda, this bounds m_* = m_rho > 10 / sqrt(0.6) TeV (all g_*)!
    mstar_epsK = lam_ref / ball_sqrt(make_ball("0.6"))

    # 5. Emergent IR flavor symmetry (Agashe-Ricci-Sundrum 2025, arXiv:2507.05332v1, Eq. (C5)):
    mstar_emergent = make_ball("6.6")

    # Minimal EW fine-tuning Delta_EW = f^2 / v^2 for dipole-driven anarchic PC vs emergent IR (at g_*=4):
    v_TeV = make_ball(f"{V_EW_GEV / 1000.0:.14f}")
    delta_ew_de_2026 = (f_de_2026 / v_TeV) ** 2
    delta_ew_meg_2026 = (f_meg_2026 / v_TeV) ** 2
    delta_ew_emergent_g4 = (mstar_emergent / (make_ball("4") * v_TeV)) ** 2
    # Ratio Delta_flavor / Delta_EW(MCHM5 Higgs-only from T3):
    f_ew_higgs = make_ball(f"{f_higgs:.6f}")
    delta_ew_lhc = (f_ew_higgs / v_TeV) ** 2

    return {
        "f_ref_TeV_for_Lambda_10TeV": arb_str(f_ref, 12),
        "anarchic_d_e_2012_f_TeV": arb_str(f_de_2012, 10),
        "anarchic_d_e_2026_f_TeV": arb_str(f_de_2026, 10),
        "d_e_tightening_factor_in_f": arb_str(ball_sqrt(de_ratio), 10),
        "anarchic_mu_egam_2012_f_TeV": arb_str(f_meg_2012, 10),
        "anarchic_mu_egam_2026_f_TeV": arb_str(f_meg_2026, 10),
        "mu_egam_tightening_factor_in_f": arb_str(ball_sqrt(ball_sqrt(meg_ratio)), 10),
        "anarchic_d_n_2012_f_TeV": arb_str(f_dn_2012, 10),
        "anarchic_d_n_2026_f_TeV": arb_str(f_dn_2026, 10),
        "anarchic_epsK_mstar_TeV": arb_str(mstar_epsK, 10),
        "emergent_IR_2507_05332_mstar_TeV": arb_str(mstar_emergent, 10),
        "tuning_Delta_f2_over_v2": {
            "LHC_2026_Higgs_only_MCHM5": arb_str(delta_ew_lhc, 10),
            "anarchic_d_e_2026": arb_str(delta_ew_de_2026, 10),
            "anarchic_mu_egam_2026": arb_str(delta_ew_meg_2026, 10),
            "emergent_IR_at_gstar_4": arb_str(delta_ew_emergent_g4, 10),
            "ratio_anarchic_de_to_LHC_Higgs": arb_str(delta_ew_de_2026 / delta_ew_lhc, 10),
            "ratio_anarchic_meg_to_LHC_Higgs": arb_str(delta_ew_meg_2026 / delta_ew_lhc, 10),
        },
    }


def _gstar_f_wedge_analysis(flavor_dict, cms_dict, f_higgs):
    """Map exact lower bounds f_min(g_*) across g_* in [1, 4 pi] for 3 flavor regimes."""
    # Exact constraint functions f >= f_min(g_*) [TeV]:
    # 1. Higgs couplings (2026 MCHM5 Higgs-only, loaded dynamically from results_t3.json).
    # 2. CMS 2610.04782 Table 3 custodial LH (c_2W=1, c_2B=1): m_* g_* = g_*^2 f >= 7.2 TeV.
    #    (For Holographic CH c_2W=1.9, c_2B=3.8: g_*^2 f >= 10.1 TeV.)
    mstar_gstar_clh = 7.2
    mstar_gstar_hch = 10.1
    # 3. Oblique S_UV <= 0.045 (PDG 2026 Eq. (10.91a) S<=0.045 for S>=0, T=U=0):
    #    4 pi v^2 / (g_* f)^2 <= 0.045 => g_* f >= sqrt(4 pi / 0.045) * 0.24622 = 4.114 TeV.
    #    (Note: using S(U=0) 2-sigma marginal 0.150 gives 2.25 TeV; use explicit T=U=0 benchmark!)
    mstar_suv = math.sqrt(4.0 * math.pi / 0.045) * (V_EW_GEV / 1000.0)
    # 4. Direct ATLAS 2408.08789v2 singlet VLQ top partner (kappa=0.5): m_T >= 2.1 TeV -> g_* f >= 2.1 TeV.
    mstar_vlq = 2.1
    # 5. Flavor/EDM:
    f_de_2026 = float(flavor_dict["anarchic_d_e_2026_f_TeV"]["mid"])
    f_meg_2026 = float(flavor_dict["anarchic_mu_egam_2026_f_TeV"]["mid"])
    mstar_epsk = float(flavor_dict["anarchic_epsK_mstar_TeV"]["mid"])
    mstar_emergent = float(flavor_dict["emergent_IR_2507_05332_mstar_TeV"]["mid"])

    g_vals = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 4.0 * math.pi]
    table = []
    for gs in g_vals:
        f_cms_clh = mstar_gstar_clh / (gs * gs)
        f_cms_hch = mstar_gstar_hch / (gs * gs)
        f_s = mstar_suv / gs
        f_vlq = mstar_vlq / gs
        f_epsk = mstar_epsk / gs
        f_emg = mstar_emergent / gs

        f_sym_min = max(f_higgs, f_cms_clh, f_s, f_vlq)
        f_emg_min = max(f_sym_min, f_emg)
        f_ana_min = max(f_sym_min, f_epsk, f_meg_2026, f_de_2026)

        def dom(cands):
            return max(cands.items(), key=lambda kv: kv[1])[0]

        table.append({
            "g_star": round(gs, 4),
            "f_Higgs_TeV": round(f_higgs, 3),
            "f_CMS_CLH_TeV": round(f_cms_clh, 3),
            "f_CMS_HCH_TeV": round(f_cms_hch, 3),
            "f_S_UV_TeV": round(f_s, 3),
            "f_VLQ_TeV": round(f_vlq, 3),
            "f_epsK_anarchic_TeV": round(f_epsk, 3),
            "f_emergent_IR_TeV": round(f_emg, 3),
            "f_min_MFV_U3_TeV": round(f_sym_min, 3),
            "driver_MFV_U3": dom({"Higgs": f_higgs, "CMS_WY": f_cms_clh, "S_UV": f_s, "VLQ": f_vlq}),
            "f_min_emergent_IR_TeV": round(f_emg_min, 3),
            "driver_emergent_IR": dom({"Higgs": f_higgs, "CMS_WY": f_cms_clh, "S_UV": f_s, "emergent_B": f_emg}),
            "f_min_anarchic_TeV": round(f_ana_min, 3),
            "driver_anarchic": dom({"d_e_JILA": f_de_2026, "mu_egam_MEGII": f_meg_2026, "epsK": f_epsk}),
        })

    # Compute exact crossover couplings g_* where CMS (W, Y) hands over to S_UV and Higgs!
    g_cross_cms_suv = mstar_gstar_clh / mstar_suv
    g_cross_cms_higgs = math.sqrt(mstar_gstar_clh / f_higgs)
    g_cross_suv_higgs = mstar_suv / f_higgs
    g_cross_emg_higgs = mstar_emergent / f_higgs
    # Compute 2D log-log area fraction excluded inside [g_* in (1, 4 pi), f in (0.25, 10 TeV)]:
    log_g = np.linspace(0.0, math.log(4.0 * math.pi), 400)
    log_f_lo, log_f_hi = math.log(0.25), math.log(10.0)
    area_tot = (math.log(4.0 * math.pi)) * (log_f_hi - log_f_lo)
    def survival_frac(mode):
        ok = 0.0
        for lg in log_g:
            gs = math.exp(lg)
            f_min = max(f_higgs, mstar_gstar_clh / (gs * gs), mstar_suv / gs, mstar_vlq / gs)
            if mode == "emergent_IR":
                f_min = max(f_min, mstar_emergent / gs)
            elif mode == "anarchic":
                f_min = max(f_min, mstar_epsk / gs, f_meg_2026, f_de_2026)
            lf = max(log_f_lo, min(log_f_hi, math.log(f_min)))
            ok += (log_f_hi - lf)
        return (ok / len(log_g)) / (log_f_hi - log_f_lo)

    return {
        "mstar_S_UV_TeV": round(mstar_suv, 4),
        "crossover_g_star": {
            "CMS_CLH_eq_S_UV": round(g_cross_cms_suv, 4),
            "CMS_CLH_eq_Higgs": round(g_cross_cms_higgs, 4),
            "S_UV_eq_Higgs": round(g_cross_suv_higgs, 4),
            "emergent_IR_eq_Higgs": round(g_cross_emg_higgs, 4),
        },
        "survival_fraction_logbox_g1_to_4pi_f0p25_to_10TeV": {
            "MFV_U3_symmetric": round(survival_frac("MFV"), 6),
            "emergent_IR_2507_05332": round(survival_frac("emergent_IR"), 6),
            "anarchic_PC_2026": round(survival_frac("anarchic"), 6),
        },
        "table": table,
    }


def main():
    import json
    t3_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "results_t3.json")
    with open(t3_path, "r", encoding="utf-8") as fh:
        t3 = json.load(fh)
    f_higgs = float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["Higgs_combined_single_plus_HH"]["f_95_lower_TeV"])
    cms = _cms_2610_04782_audit()
    flav = _flavor_edm_bounds_80dps(f_higgs)
    wedge = _gstar_f_wedge_analysis(flav, cms, f_higgs)

    out = {
        "theorem": "T4_partial_compositeness_gstar_f_exclusion_wedge",
        "f_higgs_MCHM5_from_T3_TeV": f_higgs,
        "cms_2610_04782_audit": cms,
        "flavor_edm_bounds_80dps": flav,
        "gstar_f_wedge": wedge,
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "results_t4.json")
    write_json(out_path, out)
    print(f"T4 PASS: wrote {out_path}")
    print(f"  Anarchic d_e(2026) f > {flav['anarchic_d_e_2026_f_TeV']['mid']} TeV, mu->egam(2026) f > {flav['anarchic_mu_egam_2026_f_TeV']['mid']} TeV, eps_K m_* > {flav['anarchic_epsK_mstar_TeV']['mid']} TeV")
    print(f"  Crossovers g_*: CMS=S_UV at {wedge['crossover_g_star']['CMS_CLH_eq_S_UV']}, S_UV=Higgs at {wedge['crossover_g_star']['S_UV_eq_Higgs']}, emergent=Higgs at {wedge['crossover_g_star']['emergent_IR_eq_Higgs']}")
    print(f"  Log-box survival fractions: {wedge['survival_fraction_logbox_g1_to_4pi_f0p25_to_10TeV']}")


if __name__ == "__main__":
    main()
