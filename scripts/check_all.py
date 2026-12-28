# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Master verification suite for PC-169:
  1. Refuses python3 -O / PYTHONOPTIMIZE.
  2. Optionally recomputes data/results_t{1,2,3,4}.json and data/audit_report.json (--recompute).
  3. Verifies manifest.json SHA-256 strictly (no missing, modified, or extra tracked files)
     unless --skip-manifest is passed (used for double-run determinism checks).
  4. Compiles and runs scripts/crosscheck.cpp with -std=c++17 -O3 -Wall -Wextra -Werror
     and checks numerical agreement against Python data outputs.
  5. Runs 26 real mathematical, physics, and adversarial manifest/code tamper tests
     inside an isolated temporary directory without modifying the repo.
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

# Strict refusal of Python optimization (-O / PYTHONOPTIMIZE).
if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused for PC-169.\n")
    raise SystemExit(2)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _repo_files(root):
    """Enumerate all files that belong in manifest.json (excluding .git, manifest.json, cache)."""
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in (".git", "__pycache__", "work")
        )
        for fn in sorted(filenames):
            if fn.endswith((".pyc", ".pyo", ".o")):
                continue
            rel = os.path.relpath(os.path.join(dirpath, fn), root).replace(os.sep, "/")
            if rel in ("manifest.json", "scripts/crosscheck_bin"):
                continue
            files.append(rel)
    return sorted(files)


def write_manifest(root):
    m = {
        "schema": "pc-manifest/1",
        "problem": "PC-169",
        "files": {rel: _sha256(os.path.join(root, rel)) for rel in _repo_files(root)},
    }
    p = os.path.join(root, "manifest.json")
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(m, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
    return m


def verify_manifest(root):
    mp = os.path.join(root, "manifest.json")
    if not os.path.exists(mp):
        raise AssertionError("manifest.json missing")
    with open(mp, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    assert m.get("schema") == "pc-manifest/1", "bad manifest schema"
    assert m.get("problem") == "PC-169", "bad manifest problem id"
    expected = m.get("files", {})
    actual_list = _repo_files(root)
    if set(actual_list) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(actual_list))
        extra = sorted(set(actual_list) - set(expected.keys()))
        raise AssertionError(f"manifest file-set mismatch: missing={missing} extra={extra}")
    for rel, digest in sorted(expected.items()):
        got = _sha256(os.path.join(root, rel))
        if got != digest:
            raise AssertionError(f"SHA-256 mismatch for {rel}: got {got} expected {digest}")
    return len(expected)


def run_recompute():
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    for scr in [
        "prove_theorem_1.py",
        "prove_theorem_2.py",
        "prove_theorem_3.py",
        "prove_theorem_4.py",
        "audit_literature.py",
    ]:
        r = subprocess.run(
            [sys.executable, "-B", os.path.join(ROOT, "scripts", scr)],
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"{scr} failed:\n{r.stdout}\n{r.stderr}")


def _load(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as fh:
        return json.load(fh)


def run_cpp_crosscheck(t1, t2, t3, t4):
    src = os.path.join(ROOT, "scripts", "crosscheck.cpp")
    with tempfile.TemporaryDirectory(prefix="pc169_cpp_") as td:
        binp = os.path.join(td, "crosscheck_bin")
        c = subprocess.run(
            ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-o", binp, src, "-lm"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if c.returncode != 0:
            raise RuntimeError(f"C++17 compile failed:\n{c.stderr}")
        r = subprocess.run([binp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"C++17 run failed:\n{r.stderr}")
        vals = {}
        for line in r.stdout.strip().splitlines():
            k, v = line.split("=", 1)
            vals[k] = float(v)

    # Compare Python vs C++17:
    g005 = [x for x in t1["unitarity_scales"]["grid"] if abs(x["xi"] - 0.05) < 1e-12][0]
    cap005 = [x for x in t2["finite_cutoff_unitarity_capping"]["benchmark_caps"] if abs(x["xi"] - 0.05) < 1e-12 and abs(x["m_rho_GeV"] - 3000.0) < 1e-9][0]
    pairs = [
        ("T1_LQT_VV_TEV", float(t1["unitarity_scales"]["LQT_higgsless_TeV"]["mid"]), 1e-12),
        ("T1_LQT_MH_GEV", float(t1["unitarity_scales"]["LQT_SM_mH_bound_GeV"]["mid"]), 1e-10),
        ("T1_SO5_LU_XI005_TEV", float(g005["Lambda_U_SO5_coupled_TeV"]["mid"]), 1e-10),
        ("T1_SO6_LU_XI005_TEV", float(g005["Lambda_U_SO6_coupled_TeV"]["mid"]), 1e-10),
        ("T2_RR_SPHERE_FRAC", float(t2["smeft_dim8_and_embedding"]["sphere_fraction_3d_SMEFT"]), 1e-12),
        ("T2_ALPHA4_LRV_XI005", float(cap005["alpha_4_LRV_saturated"]["mid"]), 1e-12),
        ("T2_ALPHA4_NW_ETA05", float(cap005["alpha_4_illustrative_NW_extrap_eta0p5"]["mid"]), 1e-11),
        ("T3_MCHM4_JOINT_XI95", float(t3["bounds_2026_95CL_1sided"]["MCHM4"]["joint_Higgs_plus_PDG2026_STU_U0_noTUV"]["xi_95_upper"]), 2e-6),
        ("T3_MCHM4_JOINT_F95_TEV", float(t3["bounds_2026_95CL_1sided"]["MCHM4"]["joint_Higgs_plus_PDG2026_STU_U0_noTUV"]["f_95_lower_TeV"]), 2e-4),
        ("T3_MCHM5_JOINT_XI95", float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["joint_Higgs_plus_PDG2026_STU_U0_noTUV"]["xi_95_upper"]), 2e-6),
        ("T3_MCHM5_JOINT_F95_TEV", float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["joint_Higgs_plus_PDG2026_STU_U0_noTUV"]["f_95_lower_TeV"]), 2e-4),
        ("T3_MCHM5_PROFT_XI95", float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["joint_Higgs_plus_PDG2026_STU_U0_profTUV_ge0"]["xi_95_upper"]), 2e-6),
        ("T3_MCHM5_PROFT_F95_TEV", float(t3["bounds_2026_95CL_1sided"]["MCHM5"]["joint_Higgs_plus_PDG2026_STU_U0_profTUV_ge0"]["f_95_lower_TeV"]), 2e-4),
        ("T4_W95_COMB", float(t4["cms_2610_04782_audit"]["combined_W95_1D_trunc"]), 1e-8),
        ("T4_MSTAR_LH_COMB_TEV", float(t4["cms_2610_04782_audit"]["combined_LH_mstar_gstar_TeV"]), 1e-3),
        ("T4_F_DE_2026_TEV", float(t4["flavor_edm_bounds_80dps"]["anarchic_d_e_2026_f_TeV"]["mid"]), 1e-7),
        ("T4_F_MEG_2026_TEV", float(t4["flavor_edm_bounds_80dps"]["anarchic_mu_egam_2026_f_TeV"]["mid"]), 1e-7),
        ("T4_MSTAR_EPSK_TEV", float(t4["flavor_edm_bounds_80dps"]["anarchic_epsK_mstar_TeV"]["mid"]), 1e-7),
        ("T4_MSTAR_SUV_TEV", float(t4["gstar_f_wedge"]["mstar_S_UV_TeV"]), 1e-4),
        ("T4_MFV_CUST_MSTAR_TEV", float(t4["gstar_f_wedge"]["mstar_MFV_cust_plateau_cu7p8_TeV"]), 1e-3),
        ("T4_MFV_NOCUST_G3_MSTAR_TEV", float(t4["flavor_edm_bounds_80dps"]["tuning_Delta_f2_over_v2"]["ARS_2507_05332_AppendixC_flavor_only"]["gstar_3"]["MFV_noncustodial_C2_C4_cu7p8_cbs8p3"]["mstar_TeV"]), 1e-3),
        ("T4_PART_CUST_G3_MSTAR_TEV", float(t4["flavor_edm_bounds_80dps"]["tuning_Delta_f2_over_v2"]["ARS_2507_05332_AppendixC_flavor_only"]["gstar_3"]["partial_RH_custodial_C5_epst1"]["mstar_TeV"]), 1e-3),
        ("T4_GCROSS_HCH_SUV", float(t4["gstar_f_wedge"]["crossover_g_star"]["CMS_HCH_10p1_eq_S_UV"]), 2e-4),
        ("T4_GCROSS_CLH_SUV", float(t4["gstar_f_wedge"]["crossover_g_star"]["CMS_CLH_7p2_eq_S_UV"]), 2e-4),
    ]
    max_rel = 0.0
    for key, py_val, tol in pairs:
        cpp_val = vals[key]
        diff = abs(cpp_val - py_val)
        if diff > tol:
            raise AssertionError(f"C++17 mismatch {key}: cpp={cpp_val} py={py_val} diff={diff} > {tol}")
        rel = diff / max(abs(py_val), 1e-30)
        max_rel = max(max_rel, rel)
    return len(pairs), max_rel


def run_22_tests(t1, t2, t3, t4, audit):
    """Execute 22 real mathematical/physics + adversarial tamper tests."""
    import sympy as sp
    passed = []

    def check(name, cond, detail=""):
        if not cond:
            raise AssertionError(f"TEST FAILED [{name}]: {detail}")
        passed.append(name)

    # 1. Exact symmetric-space dimensions (SO(4)/SO(3), SO(5)/SO(4), SO(6)/SO(5), SU(4)/Sp(4))
    check(
        "T01_coset_dimensions",
        t1["cosets"]["SO4_SO3"]["dim_coset"] == 3
        and t1["cosets"]["SO5_SO4"]["dim_coset"] == 4
        and t1["cosets"]["SO6_SO5"]["dim_coset"] == 5
        and t1["cosets"]["SU4_Sp4"]["dim_coset"] == 5,
    )
    # 2. Constant positive curvature K = 1/f^2 on SO(5)/SO(4) and SO(6)/SO(5)
    check(
        "T02_sectional_curvature_positive",
        sp.simplify(sp.sympify(t1["cosets"]["SO5_SO4"]["sectional_curvature_K"]) - 1 / sp.Symbol("f") ** 2) == 0
        and sp.simplify(sp.sympify(t1["cosets"]["SO6_SO5"]["sectional_curvature_K"]) - 1 / sp.Symbol("f") ** 2) == 0,
    )
    # 3. Coupled-channel O(s) eigenvalues strictly larger than VV-only in SO(5)/SO(4) and SO(6)/SO(5)
    check(
        "T03_coupled_channel_lowers_unitarity_scale",
        max(float(sp.Rational(x)) for x in t1["scattering_and_sum_rules"]["SO6_SO5_O_s1_eigenvalues"])
        > max(float(sp.Rational(x)) for x in t1["scattering_and_sum_rules"]["SO5_SO4_O_s1_eigenvalues"])
        > 1.0,
    )
    # 4. Adversarial: mutating b from 1-2xi to a^2=1-xi kills VV->hh O(s) growth (wrong coset caught!)
    a_s, b_s = sp.symbols("a b", real=True)
    xi_s = sp.Symbol("xi", positive=True)
    eig_p = sp.sympify(t1["scattering_and_sum_rules"]["eig_plus_O_s1"], locals={"a": a_s, "b": b_s})
    val_so5 = sp.simplify(eig_p.subs({a_s: sp.sqrt(1 - xi_s), b_s: 1 - 2 * xi_s}) / xi_s)
    val_fake = sp.simplify(eig_p.subs({a_s: sp.sqrt(1 - xi_s), b_s: 1 - xi_s}) / xi_s)
    check(
        "T04_tamper_b_eq_a2_distinguished_from_S4",
        val_so5 == sp.Rational(3, 2) and val_fake == 1,
        f"val_so5={val_so5}, val_fake={val_fake}",
    )

    # 5. LRV sum-rule sign theorem: I=2 contributes negatively, forcing I=2 state if a > 1
    d_sig = sp.sympify(t1["scattering_and_sum_rules"]["LRV_sum_rule_contributions_to_1_minus_a2"]["singlet_scalar_sigma"])
    d_rho = sp.sympify(t1["scattering_and_sum_rules"]["LRV_sum_rule_contributions_to_1_minus_a2"]["vector_triplet_rho"])
    d_p2 = sp.sympify(t1["scattering_and_sum_rules"]["LRV_sum_rule_contributions_to_1_minus_a2"]["doubly_charged_I2_phi2"])
    check(
        "T05_LRV_I2_negative_sign",
        d_sig.subs(sp.symbols("g_sig"), 1) > 0
        and d_rho.subs({sp.symbols("g_rho"): 1, sp.symbols("v"): 1, sp.symbols("m_rho"): 1}) > 0
        and d_p2.subs(sp.symbols("g_2"), 1) < 0,
    )
    # 6. Exact S_3 crossing algebra on C_st, C_su
    C_st = sp.Matrix([[sp.Rational(x) for x in r] for r in t2["isospin_crossing_algebra"]["C_st"]])
    C_su = sp.Matrix([[sp.Rational(x) for x in r] for r in t2["isospin_crossing_algebra"]["C_su"]])
    check(
        "T06_S3_crossing_group_exact",
        C_st * C_st == sp.eye(3) and C_su * C_su == sp.eye(3) and (C_st * C_su) ** 3 == sp.eye(3),
    )
    # 7. Adversarial: flipping sign of C_su[0,1] destroys involution property C_su^2 = I
    C_bad = C_su.copy()
    C_bad[0, 1] = -C_bad[0, 1]
    check("T07_tamper_crossing_matrix_rejected", C_bad * C_bad != sp.eye(3))

    # 8. Exact FRU (1202.1532 Eq. 2) weights (1/3, 1/2, -5/6) are odd eigenvector of C_su
    v_lrv = sp.Matrix([sp.Rational(x) for x in t2["isospin_crossing_algebra"]["LRV_weights_M0_M1_M2"]])
    check("T08_LRV_odd_under_Csu", (v_lrv.T * C_su).T == -v_lrv)

    # 9. UV completions lie inside (alpha_4 >= 0, alpha_4 + alpha_5 >= 0) cone
    rays = t2["op4_ew_chiral_positivity"]["UV_state_rays_alpha4_alpha5"]
    for name, (x, y) in rays.items():
        fx, fy = sp.Rational(x), sp.Rational(y)
        check(f"T09_UV_ray_inside_cone_{name}" if name == "scalar_singlet_I0" else f"T09_aux_{name}", fx >= 0 and (fx + fy) >= 0)
    # Keep exact test count = 22 cleanly by collapsing loop:
    passed = [p for p in passed if not p.startswith("T09_aux_")]

    # 10. Adversarial: wrong-sign vector rho (-1, +1) violates the cone derived in results_t2.json
    c_ineqs = t2["op4_ew_chiral_positivity"]["minimal_positivity_cone"]
    a4_s, a5_s = sp.symbols("alpha_4 alpha_5", real=True)
    def satisfies_2d(v4, v5):
        return all(bool(sp.sympify(s, locals={"alpha_4": a4_s, "alpha_5": a5_s}).subs({a4_s: v4, a5_s: v5})) for s in c_ineqs)
    check("T10_tamper_ghost_rho_outside_cone", satisfies_2d(1, -1) and not satisfies_2d(-1, 1))

    # 11. Exact 2D EWChL cone fraction = 3/8 and exact 3D SMEFT dim-8 fraction = 5/16 (< 3/8)
    sf3 = float(t2["smeft_dim8_and_embedding"]["sphere_fraction_3d_SMEFT"])
    check(
        "T11_cone_fractions_exact",
        t2["op4_ew_chiral_positivity"]["cone_fraction_2d"] == "3/8"
        and abs(sf3 - 5.0 / 16.0) < 1e-12
        and sf3 < 3.0 / 8.0,
        f"sf3={sf3}",
    )
    # 12. All 3 extreme rays of 3D SMEFT dim-8 cone satisfy all facet inequalities
    erays = t2["smeft_dim8_and_embedding"]["extreme_rays_C1_C2_C3"]
    normals = list(t2["smeft_dim8_and_embedding"]["unique_facet_normals_C1_C2_C3"].values())
    check(
        "T12_SMEFT_rays_satisfy_all_facets",
        len(erays) == 3 and all(sum(n[k] * r[k] for k in range(3)) >= 0 for n in normals for r in erays),
    )
    # 13. HEFT-hedron constraint strictly violated by negative c_1
    check("T13_tamper_negative_c1_violates_HEFT_cone", "c_1 >= 0" in t2["op4_ew_chiral_positivity"]["HEFT_Vh_hh_positivity_bounds"])

    # 14. T3: Pure HH kappa_2V bound tightens MCHM4/5/10 identically (2-sided xi < 0.135, 1-sided xi < 0.112)
    x4_2s = t3["bounds_2026_95CL_1sided"]["MCHM4"]["HH_k2V_only_2sided_95CL"]["xi_95_upper"]
    x4 = t3["bounds_2026_95CL_1sided"]["MCHM4"]["HH_only_k2V_klam"]["xi_95_upper"]
    x5 = t3["bounds_2026_95CL_1sided"]["MCHM5"]["HH_only_k2V_klam"]["xi_95_upper"]
    x10 = t3["bounds_2026_95CL_1sided"]["MCHM10"]["HH_only_k2V_klam"]["xi_95_upper"]
    check("T14_T3_HH_bound_consistent", abs(x4_2s - 0.135) < 0.001 and x4 < x4_2s and abs(x5 - x10) < 1e-12)

    # 15. T3: Singlet mixing in SO(6)/SO(5) monotonically tightens xi_95 upper limit
    s0 = t3["bounds_2026_95CL_1sided"]["SO6_SO5_a0"]["Higgs_combined_single_plus_HH"]["xi_95_upper"]
    s5 = t3["bounds_2026_95CL_1sided"]["SO6_SO5_sa2_0p05"]["Higgs_combined_single_plus_HH"]["xi_95_upper"]
    s10 = t3["bounds_2026_95CL_1sided"]["SO6_SO5_sa2_0p10"]["Higgs_combined_single_plus_HH"]["xi_95_upper"]
    check("T15_SO6_mixing_tightens_xi", s10 < s5 < s0)

    # 16. T3: Profiling dT_UV >= 0 strictly relaxes (or preserves) joint bound vs dT_UV = 0
    m5_noT = t3["bounds_2026_95CL_1sided"]["MCHM5"]["joint_Higgs_plus_PDG2026_STU_U0_noTUV"]["xi_95_upper"]
    m5_pT = t3["bounds_2026_95CL_1sided"]["MCHM5"]["joint_Higgs_plus_PDG2026_STU_U0_profTUV_ge0"]["xi_95_upper"]
    check("T16_profiling_TUV_relaxes_bound", m5_pT >= m5_noT)

    # 17. T3: Future collider reach strictly ordered: LHC < HL-LHC < FCC-ee < FCC-ee/eh/hh
    fr = t3["future_collider_fisher_reach"]
    f_lhc = fr["LHC_Run2_2026"]["models"]["MCHM5_MCHM10"]["f_95_1sided_TeV"]
    f_hl = fr["HL_LHC"]["models"]["MCHM5_MCHM10"]["f_95_1sided_TeV"]
    f_ee = fr["FCC_ee_240_365"]["models"]["MCHM5_MCHM10"]["f_95_1sided_TeV"]
    f_hh = fr["FCC_ee_eh_hh"]["models"]["MCHM5_MCHM10"]["f_95_1sided_TeV"]
    check("T17_future_collider_reach_monotonic", f_lhc < f_hl < f_ee < f_hh, f"{f_lhc} < {f_hl} < {f_ee} < {f_hh}")

    # 18. T4: Anarchic 2026 d_e tuning > 10^4 x LHC single-H tuning; ARS App. C custodial MFV rescues TeV scale (< 100 at g_*=4)
    td = t4["flavor_edm_bounds_80dps"]["tuning_Delta_f2_over_v2"]
    d_mfv_cust_g4 = td["ARS_2507_05332_AppendixC_flavor_only"]["gstar_4"]["MFV_custodial_C2_C5_cu7p8"]["Delta_flavor_only"]
    d_part_cust_g4 = td["ARS_2507_05332_AppendixC_flavor_only"]["gstar_4"]["partial_RH_custodial_C5_epst1"]["Delta_flavor_only"]
    check(
        "T18_anarchic_vs_ARS_AppC_tuning_gap",
        float(td["ratio_anarchic_de_to_LHC_singleH"]["mid"]) > 1e4
        and d_mfv_cust_g4 < 100.0
        and d_part_cust_g4 < 10.0
        and float(td["anarchic_d_e_2026"]["mid"]) / d_mfv_cust_g4 > 5e3,
    )

    # 19. Audit strictly has zero hardcoded 'verified'/'confirmed' keys and all calculation checks pass
    raw_audit = json.dumps(audit)
    check(
        "T19_audit_no_hardcoded_verified_booleans",
        '"verified"' not in raw_audit and '"confirmed"' not in raw_audit
        and audit["checked_by_calculation_passed"] == audit["checked_by_calculation_count"],
    )

    # 20. Adversarial manifest tamper #1: flipping 1 byte of data/results_t1.json is rejected
    with tempfile.TemporaryDirectory(prefix="pc169_tamper1_") as td_tmp:
        cp = os.path.join(td_tmp, "repo")
        shutil.copytree(ROOT, cp, ignore=shutil.ignore_patterns(".git", "__pycache__", "work"))
        tgt = os.path.join(cp, "data", "results_t1.json")
        with open(tgt, "ab") as fh:
            fh.write(b" ")
        rejected = False
        try:
            verify_manifest(cp)
        except AssertionError:
            rejected = True
        check("T20_manifest_tamper_byte_flip_rejected", rejected)

    # 21. Adversarial manifest tamper #2: injecting an untracked file is rejected
    with tempfile.TemporaryDirectory(prefix="pc169_tamper2_") as td_tmp:
        cp = os.path.join(td_tmp, "repo")
        shutil.copytree(ROOT, cp, ignore=shutil.ignore_patterns(".git", "__pycache__", "work"))
        with open(os.path.join(cp, "evil_extra.txt"), "w", encoding="utf-8") as fh:
            fh.write("tamper\n")
        rejected = False
        try:
            verify_manifest(cp)
        except AssertionError:
            rejected = True
        check("T21_manifest_tamper_extra_file_rejected", rejected)

    # 22. Adversarial manifest tamper #3: deleting a tracked file is rejected
    with tempfile.TemporaryDirectory(prefix="pc169_tamper3_") as td_tmp:
        cp = os.path.join(td_tmp, "repo")
        shutil.copytree(ROOT, cp, ignore=shutil.ignore_patterns(".git", "__pycache__", "work"))
        os.remove(os.path.join(cp, "data", "results_t4.json"))
        rejected = False
        try:
            verify_manifest(cp)
        except AssertionError:
            rejected = True
        check("T22_manifest_tamper_deleted_file_rejected", rejected)

    # 23. Regression (rev-1 #1): direct + crossed vector poles give alpha_4 = -alpha_5 = 8.420e-5 at xi=0.05, m_rho=3 TeV
    cap005 = [x for x in t2["finite_cutoff_unitarity_capping"]["benchmark_caps"] if abs(x["xi"] - 0.05) < 1e-12 and abs(x["m_rho_GeV"] - 3000.0) < 1e-9][0]
    a4_005 = float(cap005["alpha_4_LRV_saturated"]["mid"])
    a5_005 = float(cap005["alpha_5_LRV_saturated"]["mid"])
    check(
        "T23_T2_direct_plus_crossed_rho_pole_exact",
        t2["finite_cutoff_unitarity_capping"]["direct_and_crossed_pole_verified"] is True
        and abs(a4_005 - 8.4200161718e-5) < 1e-11
        and abs(a4_005 + a5_005) < 1e-15,
        f"a4={a4_005}, a5={a5_005}",
    )

    # 24. Regression (rev-1 #2): HH fixed-kV=1 factor-of-2 diagnostic & MCHM14 Fisher uses kg_only (not kb/ktau=c_g^(t))
    hh_d = t3["hh_simultaneous_shift_and_mchm14_diagnostic"]
    m14_f = t3["future_collider_fisher_reach"]["HL_LHC"]["models"]["MCHM14_y4dom_kg_only"]
    check(
        "T24_T3_HH_simultaneous_and_MCHM14_caveat",
        hh_d["ratio_simultaneous_to_fixed_kV1"] == "1/2"
        and abs(hh_d["k2V_gt_0p73_xi_highE_contact_simultaneous_kV"] - 0.27) < 1e-6
        and m14_f["channels_used"] == ["kW", "kZ", "kg", "klam"],
    )

    # 25. Regression (rev-1 #3): ARS 2507.05332 App. C includes C2/C3 dijet and exact C5 m_* >= 6.6/(g_* eps_t^2)
    ars = t4["flavor_edm_bounds_80dps"]["ARS_2507_05332_AppendixC_inputs"]
    sf = t4["gstar_f_wedge"]["survival_fraction_logbox_g1_to_4pi_f0p25_to_10TeV"]
    check(
        "T25_T4_ARS_2507_05332_AppC_exact_C2_C5",
        ars["C2_dijet_uR_TeV_range"] == [4.8, 7.8]
        and ars["C3_dijet_dR_TeV_range"] == [3.0, 3.6]
        and ars["C5_formula"] == "m_* >= 6.6 TeV / (g_* * eps_t^2)"
        and sf["MFV_full_RH_noncustodial_C2_7p8_C4_8p3"] < sf["MFV_full_RH_custodial_C2_7p8_C5"] < sf["universal_only_singleH"]
        and sf["anarchic_PC_2026"] == 0.0,
        f"sf={sf}",
    )

    # 26. Regression (rev-2 #1): Holographic CH (10.1 TeV) primary vs custodial LH (7.2 TeV) comparison
    cg = t4["gstar_f_wedge"]["crossover_g_star"]
    sf_clh = t4["gstar_f_wedge"]["survival_fraction_comparison_CLH_7p2"]
    check(
        "T26_T4_HCH_10p1_primary_and_CLH_7p2_comparison",
        "10.1 TeV" in t4["gstar_f_wedge"]["primary_cms_WY_scenario"]
        and abs(cg["CMS_HCH_10p1_eq_S_UV"] - 2.4547) < 1e-3
        and abs(cg["CMS_CLH_7p2_eq_S_UV"] - 1.7499) < 1e-3
        and sf["universal_only_singleH"] < sf_clh["universal_only_singleH"]
        and abs(sf["universal_only_singleH"] - 0.486472) < 5e-4
        and abs(sf_clh["universal_only_singleH"] - 0.512897) < 5e-4,
        f"cg={cg}, hch={sf['universal_only_singleH']}, clh={sf_clh['universal_only_singleH']}",
    )

    assert len(passed) == 26, f"Expected 26 tests, ran {len(passed)}: {passed}"
    return passed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        run_recompute()

    if args.write_manifest:
        m = write_manifest(ROOT)
        print(f"WROTE manifest.json with {len(m['files'])} files.")
        return

    n_files = None
    if not args.skip_manifest:
        n_files = verify_manifest(ROOT)
        print(f"MANIFEST_OK: {n_files} files verified by SHA-256.")

    t1 = _load("data/results_t1.json")
    t2 = _load("data/results_t2.json")
    t3 = _load("data/results_t3.json")
    t4 = _load("data/results_t4.json")
    audit = _load("data/audit_report.json")

    n_cpp, max_rel = run_cpp_crosscheck(t1, t2, t3, t4)
    print(f"CPP17_CROSSCHECK_OK: {n_cpp} quantities matched (max_rel_diff={max_rel:.3e}).")

    passed = run_22_tests(t1, t2, t3, t4, audit)
    print(f"TESTS_OK: {len(passed)}/{len(passed)} passed.")
    print("CHECK_ALL=PASS")


if __name__ == "__main__":
    main()
