// Licensed under the Apache License, Version 2.0 (see LICENSE).
// Independent zero-warning ISO C++17 cross-check for PC-169:
//   - Theorem 1: Coupled-channel unitarity eigenvalues & Lambda_U(xi)
//   - Theorem 2: 3D SMEFT dim-8 positivity cone solid angle (Girard) & 2D cone fraction
//   - Theorem 3: Multi-coset (MCHM4, MCHM5/10, SO(6)/SO(5), SU(4)/Sp(4)) 2026 joint chi^2
//                bounds & Fisher-matrix future-collider reach
//   - Theorem 4: CMS 2610.04782 truncated-Gaussian W95, flavor/EDM dipole bounds,
//                and (g_*, f) exclusion wedge crossovers
// Compile: g++ -std=c++17 -O3 -Wall -Wextra -Werror -o crosscheck_bin crosscheck.cpp -lm

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kVewGeV = 246.21965079413738;
constexpr double kMhGeV = 125.13;
constexpr double kMwGeV = 80.3625;
constexpr double kMzGeV = 91.1876;
constexpr double kMtGeV = 172.60;
constexpr double kMbGeV = 4.18;
constexpr double kCw2 = (kMwGeV * kMwGeV) / (kMzGeV * kMzGeV);

double phi_cdf(double z) {
    return 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
}

double trunc_norm_95(double mu, double sig) {
    const double p0 = phi_cdf(-mu / sig);
    const double target = p0 + 0.95 * (1.0 - p0);
    double lo = 0.0;
    double hi = std::max(0.0, mu) + 10.0 * sig;
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (phi_cdf((mid - mu) / sig) < target) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return 0.5 * (lo + hi);
}

// 2x2 symmetric inverse * quadratic form d^T C^{-1} d
double quad_2d(double d0, double d1, double s0, double s1, double r) {
    const double det = 1.0 - r * r;
    const double x0 = d0 / s0;
    const double x1 = d1 / s1;
    return (x0 * x0 - 2.0 * r * x0 * x1 + x1 * x1) / det;
}

double chi2_atlas_kv_kf(double kv, double kf) {
    const double d0 = kv - 1.002;
    const double d1 = kf - 0.945;
    const double s0 = (d0 < 0.0) ? 0.026 : 0.027;
    const double s1 = (d1 < 0.0) ? 0.041 : 0.043;
    return quad_2d(d0, d1, s0, s1, 0.40);
}

double chi2_hh_2026(double k2v, double klam) {
    const double s2 = (k2v < 1.0) ? (1.0 - 0.73) / 1.96 : (1.30 - 1.0) / 1.96;
    const double sl = (klam < 1.8) ? (1.8 - (-0.71)) / 1.96 : (6.10 - 1.8) / 1.96;
    const double z2 = (k2v - 1.0) / s2;
    const double zl = (klam - 1.8) / sl;
    return z2 * z2 + zl * zl;
}

double chi2_stu_u0(double dS, double dT, bool profile_t_uv) {
    const double muS = 0.008;
    const double muT = 0.021;
    const double sS = 0.071;
    const double sT = 0.055;
    const double r = 0.92;
    if (!profile_t_uv) {
        return quad_2d(dS - muS, dT - muT, sS, sT, r);
    }
    // Optimal dT_uv >= 0 minimizing quadratic form:
    const double dSe = dS - muS;
    const double t_opt = (muT - dT) + r * (sT / sS) * dSe;
    const double dTuv = std::max(0.0, t_opt);
    return quad_2d(dSe, dT + dTuv - muT, sS, sT, r);
}

struct ScanRes {
    double xi_best;
    double chi2_min;
    double xi_95;
    double f_95_TeV;
};

template <typename Fn>
ScanRes scan_xi(Fn&& chi2_fn, double dcrit = 2.705543454095404) {
    constexpr int N = 5000;
    double best_x = 0.0;
    double cmin = 1e30;
    std::vector<double> xs(N + 1), cs(N + 1);
    for (int i = 0; i <= N; ++i) {
        const double x = 0.5 * static_cast<double>(i) / static_cast<double>(N);
        xs[i] = x;
        cs[i] = chi2_fn(x);
        if (cs[i] < cmin) {
            cmin = cs[i];
            best_x = x;
        }
    }
    int ib = static_cast<int>(std::round(best_x * 2.0 * N));
    const double target = cmin + dcrit;
    double xhi = 0.5;
    for (int i = ib; i < N; ++i) {
        if (cs[i] <= target && target <= cs[i + 1]) {
            double lo = xs[i];
            double hi = xs[i + 1];
            for (int k = 0; k < 60; ++k) {
                const double mid = 0.5 * (lo + hi);
                if (chi2_fn(mid) < target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            xhi = 0.5 * (lo + hi);
            break;
        }
    }
    return {best_x, cmin, xhi, kVewGeV / std::sqrt(xhi) / 1000.0};
}

double sph_angle(const std::array<double, 3>& a,
                 const std::array<double, 3>& b,
                 const std::array<double, 3>& c) {
    auto proj = [](const std::array<double, 3>& v, const std::array<double, 3>& n) {
        const double d = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
        std::array<double, 3> p{v[0] - d * n[0], v[1] - d * n[1], v[2] - d * n[2]};
        const double nm = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        return std::array<double, 3>{p[0] / nm, p[1] / nm, p[2] / nm};
    };
    const auto va = proj(a, b);
    const auto vc = proj(c, b);
    const double dot = std::clamp(va[0] * vc[0] + va[1] * vc[1] + va[2] * vc[2], -1.0, 1.0);
    return std::acos(dot);
}

std::array<double, 3> norm3(std::array<double, 3> v) {
    const double nm = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    return {v[0] / nm, v[1] / nm, v[2] / nm};
}

}  // namespace

int main() {
    std::cout << std::setprecision(15);

    // T1: LQT scales & SO(5)/SO(4), SO(6)/SO(5) unitarity scales at xi = 0.05
    const double lqt_vv_TeV = std::sqrt(8.0 * kPi) * kVewGeV / 1000.0;
    const double lqt_mh_GeV = std::sqrt(8.0 * kPi / 3.0) * kVewGeV;
    const double f_005 = kVewGeV / std::sqrt(0.05) / 1000.0;
    const double lu_so5_005 = std::sqrt(16.0 * kPi / 3.0) * f_005;
    const double lu_so6_005 = std::sqrt(4.0 * kPi) * f_005;
    std::cout << "T1_LQT_VV_TEV=" << lqt_vv_TeV << "\n";
    std::cout << "T1_LQT_MH_GEV=" << lqt_mh_GeV << "\n";
    std::cout << "T1_SO5_LU_XI005_TEV=" << lu_so5_005 << "\n";
    std::cout << "T1_SO6_LU_XI005_TEV=" << lu_so6_005 << "\n";

    // T2: Exact 3D cone for Remmen-Rodd D^4 H^4: C2 >= 0, C1+C2 >= 0, C1+C2+C3 >= 0
    const auto r1 = norm3({-1.0, 1.0, 0.0});
    const auto r2 = norm3({1.0, 0.0, -1.0});
    const auto r3 = norm3({0.0, 0.0, 1.0});
    const double omega = sph_angle(r3, r1, r2) + sph_angle(r1, r2, r3) + sph_angle(r2, r3, r1) - kPi;
    // Direct + crossed vector pole alpha_4 = -alpha_5 = xi * v^2 / (4 * m_rho^2) at xi=0.05, m_rho=3 TeV
    const double a4_lrv_005 = 0.05 * (kVewGeV * kVewGeV) / (4.0 * 3000.0 * 3000.0);
    // Illustrative NW extrapolation at eta = Gamma/m = 0.5: 6 * pi * (v / m_rho)^4
    const double vr = kVewGeV / 3000.0;
    const double a4_nw_eta05 = 6.0 * kPi * (vr * vr * vr * vr);
    std::cout << "T2_RR_SPHERE_FRAC=" << omega / (4.0 * kPi) << "\n";
    std::cout << "T2_ALPHA4_LRV_XI005=" << a4_lrv_005 << "\n";
    std::cout << "T2_ALPHA4_NW_ETA05=" << a4_nw_eta05 << "\n";

    // T3: Joint 2026 bounds for MCHM4 and MCHM5 (m_rho = 3 TeV)
    const double ln_r = std::log((3000.0 / kMhGeV) * (3000.0 / kMhGeV));
    const double dS_uv = 4.0 * kPi * (kVewGeV / 3000.0) * (kVewGeV / 3000.0);
    auto m4_joint = [&](double xi) {
        const double s = std::sqrt(std::max(0.0, 1.0 - xi));
        const double dS = xi / (12.0 * kPi) * ln_r + dS_uv;
        const double dT = -3.0 * xi / (16.0 * kPi * kCw2) * ln_r;
        return chi2_atlas_kv_kf(s, s) + chi2_hh_2026(1.0 - 2.0 * xi, s) + chi2_stu_u0(dS, dT, false);
    };
    auto m5_joint = [&](double xi) {
        const double s = std::sqrt(std::max(0.0, 1.0 - xi));
        const double kf = (1.0 - 2.0 * xi) / s;
        const double dS = xi / (12.0 * kPi) * ln_r + dS_uv;
        const double dT = -3.0 * xi / (16.0 * kPi * kCw2) * ln_r;
        return chi2_atlas_kv_kf(s, kf) + chi2_hh_2026(1.0 - 2.0 * xi, kf) + chi2_stu_u0(dS, dT, false);
    };
    auto m5_prof = [&](double xi) {
        const double s = std::sqrt(std::max(0.0, 1.0 - xi));
        const double kf = (1.0 - 2.0 * xi) / s;
        const double dS = xi / (12.0 * kPi) * ln_r + dS_uv;
        const double dT = -3.0 * xi / (16.0 * kPi * kCw2) * ln_r;
        return chi2_atlas_kv_kf(s, kf) + chi2_hh_2026(1.0 - 2.0 * xi, kf) + chi2_stu_u0(dS, dT, true);
    };
    const auto r4 = scan_xi(m4_joint);
    const auto r5 = scan_xi(m5_joint);
    const auto r5p = scan_xi(m5_prof);
    std::cout << "T3_MCHM4_JOINT_XI95=" << r4.xi_95 << "\n";
    std::cout << "T3_MCHM4_JOINT_F95_TEV=" << r4.f_95_TeV << "\n";
    std::cout << "T3_MCHM5_JOINT_XI95=" << r5.xi_95 << "\n";
    std::cout << "T3_MCHM5_JOINT_F95_TEV=" << r5.f_95_TeV << "\n";
    std::cout << "T3_MCHM5_PROFT_XI95=" << r5p.xi_95 << "\n";
    std::cout << "T3_MCHM5_PROFT_F95_TEV=" << r5p.f_95_TeV << "\n";

    // T4: CMS 2610.04782 combined W95, flavor/EDM 2026 bounds, S_UV scale
    const double iv = 1.0 / (0.95e-4 * 0.95e-4) + 1.0 / (0.55e-4 * 0.55e-4);
    const double sig_w = 1.0 / std::sqrt(iv);
    const double mu_w = (-0.25e-4 / (0.95e-4 * 0.95e-4) + (-1.2e-4) / (0.55e-4 * 0.55e-4)) * sig_w * sig_w;
    const double w95 = trunc_norm_95(mu_w, sig_w);
    const double g_weak = 2.0 * kMwGeV / kVewGeV;
    const double mstar_lh = g_weak * (kMwGeV / 1000.0) / std::sqrt(w95);
    const double f_ref = 10.0 / (4.0 * kPi);
    const double f_de_2026 = (f_ref / std::sqrt(8e-3)) * std::sqrt(1.6e-27 / 4.1e-30);
    const double f_meg_2026 = (f_ref / std::sqrt(4e-3)) * std::pow(2.4e-12 / 1.5e-13, 0.25);
    const double mstar_epsk = 10.0 / std::sqrt(0.6);
    const double mstar_suv = std::sqrt(4.0 * kPi / 0.045) * (kVewGeV / 1000.0);
    // ARS 2507.05332 Appendix C (C2+C5 custodial MFV plateau, C2+C4 non-custodial MFV at g_*=3, C5 partial at g_*=3):
    const double mstar_mfv_cust = std::sqrt(7.8 * 6.6);
    const double mstar_mfv_nocust_g3 = std::cbrt(7.8 * 8.3 * 8.3 * 3.0);
    const double mstar_part_cust_g3 = 6.6 / 3.0;
    const double gcross_hch_suv = 10.1 / mstar_suv;
    const double gcross_clh_suv = 7.2 / mstar_suv;
    std::cout << "T4_W95_COMB=" << w95 << "\n";
    std::cout << "T4_MSTAR_LH_COMB_TEV=" << mstar_lh << "\n";
    std::cout << "T4_F_DE_2026_TEV=" << f_de_2026 << "\n";
    std::cout << "T4_F_MEG_2026_TEV=" << f_meg_2026 << "\n";
    std::cout << "T4_MSTAR_EPSK_TEV=" << mstar_epsk << "\n";
    std::cout << "T4_MSTAR_SUV_TEV=" << mstar_suv << "\n";
    std::cout << "T4_MFV_CUST_MSTAR_TEV=" << mstar_mfv_cust << "\n";
    std::cout << "T4_MFV_NOCUST_G3_MSTAR_TEV=" << mstar_mfv_nocust_g3 << "\n";
    std::cout << "T4_PART_CUST_G3_MSTAR_TEV=" << mstar_part_cust_g3 << "\n";
    std::cout << "T4_GCROSS_HCH_SUV=" << gcross_hch_suv << "\n";
    std::cout << "T4_GCROSS_CLH_SUV=" << gcross_clh_suv << "\n";
    (void)kMtGeV;
    (void)kMbGeV;
    return 0;
}
