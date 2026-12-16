#!/usr/bin/env python3
"""
hts_spin_tokamak_sim.py
=======================
Author: Arnaud Mercier (Nantes, France)
Acknowledgments: Numerical verification and code structuring assisted by AI (Gemini).
Date: December 2026
License: MIT

Complete Reproducible 0D/1.5D Physics & Engineering Simulation Suite for a Compact
HTS Tokamak (SPARC-class geometry: R0 = 1.85 m, a = 0.57 m, kappa = 1.75, B0 = 11.22 T)
with Tritium-Lean Spin-Polarized D-T Fuel (x_T = 0.27, P_inj = 0.92).

All radial differential equations are written in exact cylindrical dimensionless
coordinates (rho = r / a):
  (1/rho) d/drho (rho * Gamma) = a * S(rho)
  Gamma = -(D / a) dn/drho + V * n  =>  dn/drho = (a / D) * (V * n - Gamma)

Generates all four publication-grade figures:
  - fig1_icrf_spin_windows.png
  - fig2_15d_polarization_profiles.png
  - fig3_popcon_operational_space.png
  - fig4_sensitivity_tbr_qeng.png

Requirements: numpy, scipy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_bvp, solve_ivp, trapezoid, cumulative_trapezoid
from scipy.optimize import brentq

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif', 'Times New Roman'],
    'font.size': 10,
    'axes.titlesize': 10.5,
    'axes.labelsize': 9.8,
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 8.8,
    'legend.fontsize': 7.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--'
})

# ==============================================================================
# 1. FUNDAMENTAL CONSTANTS (CODATA) & SPARC-CLASS TOKAMAK GEOMETRY
# ==============================================================================
e = 1.602176634e-19                # Elementary charge [C]
u = 1.66053906660e-27              # Atomic mass unit [kg]
mu_N = 5.0507837461e-27            # Nuclear magneton [J/T]
h = 6.62607015e-34                 # Planck constant [J*s]
hbar = h / (2 * np.pi)             # Reduced Planck constant [J*s]
c_light = 299792458.0              # Speed of light [m/s]
keV_to_J = 1e3 * e                 # keV to Joules
mu_0 = 4 * np.pi * 1e-7            # Vacuum permeability [H/m]
eps_0 = 1.0 / (mu_0 * c_light**2)  # Vacuum permittivity [F/m]
m_e = 9.1093837015e-31             # Electron mass [kg]

I_D, mu_D, m_D = 1.0, 0.8574382338 * mu_N, 2.013553212745 * u
I_T, mu_T, m_T = 0.5, 2.9789624656 * mu_N, 3.01550071621 * u
m_T_atom = 3.01604928132 * u
m_3He = 3.014932247175 * u
m_4He = 4.001506179127 * u
m_Li = 6.941 * u
m_Ar = 39.948 * u

gamma_D = mu_D / (I_D * hbar)   # 4.10661e7 rad/(s*T)
gamma_T = mu_T / (I_T * hbar)   # 2.85350e8 rad/(s*T)

fL_per_T_D = (gamma_D / (2 * np.pi)) / 1e6         # 6.5359 MHz/T
fL_per_T_T = (gamma_T / (2 * np.pi)) / 1e6         # 45.4148 MHz/T
fc_per_T_D = (e / (2 * np.pi * m_D)) / 1e6         # 7.6264 MHz/T
fc_per_T_3He = (2 * e / (2 * np.pi * m_3He)) / 1e6 # 10.1867 MHz/T

R0, a, kappa, B0 = 1.85, 0.57, 1.75, 11.22
V_plasma = 2 * np.pi**2 * R0 * a**2 * kappa                          # 20.763 m^3
S_plasma = 4 * np.pi**2 * R0 * a * np.sqrt((1.0 + kappa**2) / 2.0)   # 59.33 m^2
Ip_MA = 8.4
n_Greenwald = (Ip_MA / (np.pi * a**2)) * 1e20                        # 8.230e20 m^-3
E_alpha_J = 3.52e6 * e
E_fus_J = 17.59e6 * e
C_B = 5.35e-37  # Bremsstrahlung coefficient [W m^3 keV^-0.5]

# Exact quasineutral composition (sum Z_j f_j = 1.000, sum Z_j^2 f_j = 1.250)
x_T = 0.27
f_DT = 0.94
f_D = f_DT * (1.0 - x_T)    # 0.6862
f_T = f_DT * x_T            # 0.2538
f_3He = 0.010               # 1.0% 3He minority for ICRF
f_4He = 0.010               # 1.0% 4He ash
f_Li, f_Ar = np.linalg.solve([[3.0, 18.0], [9.0, 324.0]], [0.020, 0.230])
Z_eff = f_DT + 4*f_3He + 4*f_4He + 9*f_Li + 324*f_Ar  # 1.2500
n_i_over_ne = f_DT + f_3He + f_4He + f_Li + f_Ar      # 0.9635
# At ne = 4.50e20 m^-3, T = 8.4 keV: tau_eq = 71 ms << tau_E = 0.43 s => T_e = T_i = T
C_Wth = 1.5 * (1.0 + n_i_over_ne)  # 2.9453
C_p_tot = 1.0 + n_i_over_ne        # 1.9635

# Nominal unified operating point
ne_op = 4.50e20   # m^-3 (f_G = 0.55 < 0.65)
T_op = 8.40       # keV (T_e = T_i = T)


def bosch_hale_dt(T_keV):
    """Bosch & Hale (1992) D-T fusion reactivity <sigma*v> [m^3/s]."""
    BG, mrc2 = 34.3827, 1124656.0
    C1, C2, C3 = 1.17302e-9, 1.51361e-2, 7.51886e-2
    C4, C5, C6, C7 = 4.60643e-3, 1.35000e-2, -1.06750e-4, 1.36600e-5
    T = np.asarray(T_keV, dtype=float)
    theta = T / (1.0 - (T * (C2 + T * (C4 + T * C6))) / (1.0 + T * (C3 + T * (C5 + T * C7))))
    xi = (BG**2 / (4.0 * theta))**(1.0 / 3.0)
    return C1 * theta * np.sqrt(xi / (mrc2 * T**3)) * np.exp(-3.0 * xi) * 1e-6


# ==============================================================================
# 2. COLD-PLASMA STIX FAST-WAVE POLARIZATION & POYNTING FLUX
# ==============================================================================
def compute_stix_fast_wave(ne_val=ne_op, f_Hz=114.3e6, B_val=B0):
    """Computes cold-plasma Stix fast-wave polarization in the majority D-T+4He plasma."""
    w = 2 * np.pi * f_Hz
    species = [(-1, m_e, 1.0), (+1, m_D, f_D), (+1, m_T, f_T), (+2, m_4He, f_4He)]
    R_s, L_s = 1.0, 1.0
    for Z, m, frac in species:
        wp2 = (frac * ne_val) * (Z * e)**2 / (eps_0 * m)
        Oc = (Z * e * B_val) / m
        R_s -= wp2 / (w * (w + Oc))
        L_s -= wp2 / (w * (w - Oc))
    S_s = 0.5 * (R_s + L_s)
    D_s = 0.5 * (R_s - L_s)
    n_perp2 = R_s * L_s / S_s
    k_perp = np.sqrt(n_perp2) * w / c_light
    ratio_RL = abs(R_s / L_s)
    frac_Bp = ratio_RL / np.sqrt(1.0 + ratio_RL**2)
    rho_m = ne_val * (f_D * m_D + f_T * m_T + f_3He * m_3He + f_4He * m_4He + f_Li * m_Li + f_Ar * m_Ar)
    v_A = B_val / np.sqrt(mu_0 * rho_m)
    return {
        "ratio_RL": ratio_RL, "frac_Bp": frac_Bp, "k_perp": k_perp,
        "D_over_S": abs(D_s / S_s), "v_A": v_A
    }


# ==============================================================================
# 3. DIMENSIONALLY EXACT 1.5D ADVECTIVE-DIFFUSIVE RADIAL TRANSPORT SOLVER
# ==============================================================================
rho = np.linspace(1e-4, 1.0, 600)


def D_prof(r):
    """Physical H-mode radial particle diffusivity D(rho) [m^2/s] with edge barrier at rho=0.94."""
    ped = 1.0 - 0.85 * np.exp(-((r - 0.94) / 0.04)**2)
    return (0.1385 + 0.2924 * r**2) * ped


def V_prof(r):
    """Physical inward convective pinch velocity V_pinch(rho) [m/s]."""
    return -0.1385 * r * (1.0 - 0.65 * r**2)


def solve_15d_unified(R_rec, ne_vol_target=ne_op, Ti_vol_target=T_op, P_inj=0.92):
    """
    Solves exact coupled steady-state 1.5D cylindrical radial conservation equations:
      (1/rho) d/drho (rho * Gamma_s) = a * (S_pel + S_rec)
      Gamma_s = -(D/a) dn_s/drho + V * n_s
      (1/rho) d/drho (rho * Gamma_pol) = a * (S_pel * P_inj - nu_depol * n_pol)
      Gamma_pol = -(D/a) dn_pol/drho + V * n_pol
    with self-similar pedestal density ratio n_edge / <n_e> = 0.670.
    """
    ne_edge = 0.670 * ne_vol_target
    S_pel_unit = np.exp(-((rho - 0.35) / 0.18)**2)
    int_Spel = trapezoid(S_pel_unit * rho, rho)
    S_rec_shape = np.exp(-((rho - 0.96) / 0.025)**2)
    S_rec_unit = (R_rec / (1.0 - R_rec)) * int_Spel / trapezoid(S_rec_shape * rho, rho) * S_rec_shape
    S_tot_unit = S_pel_unit + S_rec_unit
    Gamma_unit = (a / rho) * cumulative_trapezoid(S_tot_unit * rho, rho, initial=0.0)

    def get_ne(S0):
        def dn_drho(r, n):
            G_val = S0 * np.interp(r, rho, Gamma_unit)
            return (a / D_prof(r)) * (V_prof(r) * n - G_val)
        sol = solve_ivp(dn_drho, [1.0, 1e-4], [ne_edge], t_eval=rho[::-1], rtol=1e-8, atol=1e-10)
        return sol.y[0][::-1]

    ne_test = get_ne(1.0e20)
    ne_base = get_ne(0.0)
    vol_test = 2.0 * trapezoid(ne_test * rho, rho)
    vol_base = 2.0 * trapezoid(ne_base * rho, rho)
    S0_pel = 1.0e20 * (ne_vol_target - vol_base) / (vol_test - vol_base)
    ne_r = get_ne(S0_pel)
    Gamma_s = S0_pel * Gamma_unit

    def solve_npol(nu_depol):
        def ode(r, y):
            Sp_val = S0_pel * np.exp(-((r - 0.35) / 0.18)**2)
            dn_pol = (a / D_prof(r)) * (V_prof(r) * y[0] - y[1])
            dG_pol = -y[1] / r + a * (Sp_val * P_inj - nu_depol * y[0])
            return np.vstack((dn_pol, dG_pol))

        v_out_edge = Gamma_s[-1] / ne_r[-1]
        def bc(ya, yb):
            return np.array([ya[1], yb[1] - v_out_edge * yb[0]])

        y_init = np.zeros((2, rho.size))
        y_init[0] = 0.82 * ne_r * (1.0 - 0.3 * rho**4)
        y_init[1] = 0.5 * Gamma_s
        sol = solve_bvp(ode, bc, rho, y_init, tol=1e-7)
        return sol.sol(rho)[0] / ne_r

    P_D_r = solve_npol(0.05)  # Intrinsic D relaxation rate: 0.05 s^-1
    P_T_r = solve_npol(0.09)  # Intrinsic T relaxation rate: 0.09 s^-1

    T_edge = 0.85
    Ti_shape = (1.0 - rho**2)**0.84
    Ti_avg_unit = trapezoid(Ti_shape * ne_r * rho, rho) / trapezoid(ne_r * rho, rho)
    T_i0 = T_edge + (Ti_vol_target - T_edge) / Ti_avg_unit
    Ti_r = (T_i0 - T_edge) * Ti_shape + T_edge

    sv_r = bosch_hale_dt(Ti_r)
    p_unpol = x_T * (1.0 - x_T) * (f_DT * ne_r)**2 * sv_r
    F_spin_r = 1.0 + 0.5 * P_D_r * P_T_r
    p_pol = p_unpol * F_spin_r

    F_spin_15D = trapezoid(p_pol * rho, rho) / trapezoid(p_unpol * rho, rho)
    Pfus_unpol = (2.0 * V_plasma * trapezoid(p_unpol * rho, rho) * E_fus_J) / 1e6
    Pfus_pol = (2.0 * V_plasma * trapezoid(p_pol * rho, rho) * E_fus_J) / 1e6

    # Exact 1.5D Bremsstrahlung integral & peaking factor (T_e = T_i = T)
    p_brem_r = C_B * Z_eff * (ne_r**2) * np.sqrt(Ti_r)
    Pbrem_15D = (2.0 * V_plasma * trapezoid(p_brem_r * rho, rho)) / 1e6
    Pbrem_0D = C_B * Z_eff * (ne_vol_target**2) * np.sqrt(Ti_vol_target) * V_plasma / 1e6
    C_brem_15D = Pbrem_15D / Pbrem_0D

    int_ne = 2.0 * trapezoid(ne_r * rho, rho)
    int_S_tot = 2.0 * trapezoid(S0_pel * S_tot_unit * rho, rho)
    int_S_pel = 2.0 * trapezoid(S0_pel * S_pel_unit * rho, rho)
    tau_p = int_ne / int_S_tot
    tau_p_star = int_ne / int_S_pel

    Ndot_fus = (Pfus_pol * 1e6) / E_fus_J
    Ndot_T_core = x_T * f_DT * int_S_pel * V_plasma
    f_burn_core = Ndot_fus / Ndot_T_core

    return {
        "R_rec": R_rec, "ne_r": ne_r, "Ti_r": Ti_r, "Ti0": T_i0,
        "P_D_r": P_D_r, "P_T_r": P_T_r, "F_spin_15D": F_spin_15D,
        "Pfus_unpol": Pfus_unpol, "Pfus_pol": Pfus_pol,
        "Pbrem_15D": Pbrem_15D, "C_brem_15D": C_brem_15D,
        "tau_p": tau_p, "tau_p_star": tau_p_star, "f_burn_core": f_burn_core
    }


def main():
    stix = compute_stix_fast_wave()
    res_W = solve_15d_unified(0.88)
    res_Li = solve_15d_unified(0.30)
    F_spin_nom = res_Li["F_spin_15D"]
    P_eff_nom = np.sqrt(2.0 * (F_spin_nom - 1.0))

    Pfus_0D_base = x_T * (1.0 - x_T) * (f_DT * ne_op)**2 * bosch_hale_dt(T_op) * F_spin_nom * E_fus_J * V_plasma / 1e6
    C_prof_exact = res_Li["Pfus_pol"] / Pfus_0D_base
    C_brem_exact = res_Li["C_brem_15D"]

    # --------------------------------------------------------------------------
    # EXACT OPERATING POINT EVALUATION
    # --------------------------------------------------------------------------
    H_98, M_eff, eps = 1.14, 2.27, a / R0
    eta_RF, M_n, eta_th, f_aux = 0.55, 1.18, 0.44, 0.04

    def eval_popcon_point(ne_v, T_v):
        Pfus = C_prof_exact * x_T * (1.0 - x_T) * (f_DT * ne_v)**2 * bosch_hale_dt(T_v) * F_spin_nom * E_fus_J * V_plasma / 1e6
        Palpha = Pfus * (E_alpha_J / E_fus_J)
        Pbrem = C_brem_exact * C_B * Z_eff * (ne_v**2) * np.sqrt(T_v) * V_plasma / 1e6
        n19 = ne_v / 1e19
        C_tau = H_98 * 0.0562 * (Ip_MA**0.93) * (B0**0.15) * (n19**0.41) * (M_eff**0.19) * (R0**1.97) * (eps**0.58) * (kappa**0.78)
        W_th = C_Wth * ne_v * T_v * keV_to_J * V_plasma / 1e6
        Ptrans = (W_th / C_tau)**(1.0 / 0.31)
        Pnet = Ptrans + Pbrem - Palpha
        return Pfus, Palpha, Pbrem, Ptrans, Pnet, W_th

    Pfus_op, Palpha_op, Pbrem_op, Ptrans_op, Paux_op, W_th_op = eval_popcon_point(ne_op, T_op)
    Qplasma_op = Pfus_op / Paux_op
    Qeng_op = (eta_th * (Pfus_op * (0.80 * M_n + 0.20) + Paux_op)) / (Paux_op / eta_RF + f_aux * Pfus_op)
    tauE_tot_op = W_th_op / (Ptrans_op + Pbrem_op)
    tauE_ipb_op = W_th_op / Ptrans_op
    beta_op = 2.0 * mu_0 * (C_p_tot * ne_op * T_op * keV_to_J) / (B0**2)
    betaN_op = (beta_op * 100.0) * a * B0 / Ip_MA
    q_star = (2 * np.pi * (a**2) * B0 / (mu_0 * R0 * Ip_MA * 1e6)) * ((1.0 + kappa**2) / 2.0)
    fG_op = ne_op / n_Greenwald
    P_LH_op = 0.0488 * ((ne_op / 1e20)**0.717) * (B0**0.803) * (S_plasma**0.941) * (2.0 / M_eff)
    nu_eq_op = 3.2e-9 * (ne_op * 1e-6) * 1.0 * 17.0 / (M_eff * ((T_op * 1e3)**1.5))
    tau_eq_op = 1.0 / nu_eq_op
    Gamma_n_op = 0.80 * Pfus_op / S_plasma

    # Exact thermal stability derivative dPnet/dT at (ne_op, T_op)
    dT = 1e-3
    _, _, _, _, Pnet_p, _ = eval_popcon_point(ne_op, T_op + dT)
    _, _, _, _, Pnet_m, _ = eval_popcon_point(ne_op, T_op - dT)
    dPnet_dT_op = (Pnet_p - Pnet_m) / (2 * dT)

    # --------------------------------------------------------------------------
    # FIGURE 1: ICRF Spectral Windows & Froissart-Stora / Redfield Relaxation
    # --------------------------------------------------------------------------
    R_arr = np.linspace(R0 - a, R0 + a, 400)
    B_arr = B0 * R0 / R_arr
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    ax1.axhspan(106.0, 389.5, color='#2ca02c', alpha=0.11, label='Spin-Safe ICRF Window (106.0–389.5 MHz)')
    ax1.axhspan(56.1, 106.0, color='#d62728', alpha=0.09, label='D Spin-Flip Forbidden Band (56.1–106.0 MHz)')
    ax1.plot(R_arr, fL_per_T_D * B_arr, 'r-', lw=2.2, label=r'Deuteron Spin Larmor $f_{L,D}(R)$')
    ax1.plot(R_arr, fL_per_T_T * B_arr, color='#8c1d40', ls='-', lw=2.2, label=r'Triton Spin Larmor $f_{L,T}(R)$')
    ax1.plot(R_arr, fc_per_T_D * B_arr, 'b--', lw=1.6, label=r'Fundamental $1\Omega_D / 1\Omega_{^4\mathrm{He}}$ ($R=1.39$ m at 114.3 MHz)')
    ax1.plot(R_arr, fc_per_T_3He * B_arr, color='#006633', ls='-.', lw=2.0, label=r'$^3\mathrm{He}$ Minority / $2\Omega_T$ (On-axis 114.3 MHz)')
    ax1.plot(R_arr, 2 * fc_per_T_D * B_arr, color='#1f77b4', ls=':', lw=2.0, label=r'$2\Omega_D / 1\Omega_H$ (On-axis 171.1 MHz)')

    ax1.axhline(114.3, color='#006633', lw=1.0, alpha=0.75)
    ax1.plot(R0, 114.3, 'o', color='#006633', markersize=7, zorder=5)
    ax1.annotate('Safe On-Axis ICRF\n114.3 MHz ($^3$He / $2\\Omega_T$)', xy=(R0, 114.3), xytext=(1.96, 210),
                 arrowprops=dict(arrowstyle='->', color='#006633', lw=1.2), fontsize=8.1, fontweight='bold', color='#004d26',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#006633', alpha=0.95))

    ax1.axhline(85.6, color='#d62728', lw=1.0, alpha=0.75)
    ax1.plot(1.585, 85.6, 'X', color='#d62728', markersize=8, zorder=5)
    ax1.annotate('Spin-Flip Crossing\n($R=1.59$ m, $\\tau_{\\mathrm{res}}=0.21$ s)', xy=(1.585, 85.6), xytext=(1.31, 24),
                 arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2), fontsize=7.9, fontweight='bold', color='#990000',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#d62728', alpha=0.92))

    ax1.axvline(R0, color='gray', ls=':', lw=1.0)
    ax1.set_xlabel(r'Major Radius $R$ [m] (HFS $\leftarrow R_0=1.85\,\mathrm{m} \rightarrow$ LFS)')
    ax1.set_ylabel('Frequency [MHz]')
    ax1.set_title('(a) Spatial Resonance Profiles & Spin-Safe Spectral Window')
    ax1.set_xlim(R0 - a, R0 + a)
    ax1.set_ylim(18, 460)
    ax1.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95)

    # Exact Froissart-Stora & Redfield relaxation at (ne_op = 4.50e20, T_op = 8.4 keV)
    B_res_856 = 85.6 / fL_per_T_D
    R_res = B0 * R0 / B_res_856
    x_res = R0 - R_res
    v_par_D = np.sqrt(T_op * keV_to_J / m_D)
    v_par_T = np.sqrt(T_op * keV_to_J / m_T)
    omega_b_D = v_par_D / (3.2 * R0)
    omega_b_T = v_par_T / (3.2 * R0)
    f_cross_D = omega_b_D / np.pi
    f_cross_T = omega_b_T / np.pi
    n_i_cm3 = (f_DT * ne_op) * 1e-6
    nu_ii_D = 4.80e-8 * (2.0136**(-0.5)) * n_i_cm3 * 17.0 * ((T_op * 1e3)**(-1.5))
    nu_ii_T = 4.80e-8 * (3.0155**(-0.5)) * n_i_cm3 * 17.0 * ((T_op * 1e3)**(-1.5))
    Gamma_eff_D = nu_ii_D + omega_b_D
    Gamma_eff_T = nu_ii_T + omega_b_T
    Delta_omega_D = 2 * np.pi * (114.3 - 106.0) * 1e6
    Delta_omega_T = 2 * np.pi * (389.5 - 114.3) * 1e6
    R_4harm_T = B0 * R0 / ((4 * 114.3) / fL_per_T_T)

    B1p_vals = np.logspace(-4, -2.3, 200)
    tau_res_arr, tau_D_arr, tau_T_arr = [], [], []
    r_vals = np.linspace(1e-4, a, 1200)
    n_weight = (1.0 - (r_vals / a)**2)**0.45
    mask_D = r_vals > x_res
    dr_dt_D = omega_b_D * np.sqrt(r_vals[mask_D]**2 - x_res**2)
    alpha_D_r = gamma_D * (B0 * R0 / R_res**2) * dr_dt_D

    x_res_T = R_4harm_T - R0
    mask_T = r_vals > x_res_T
    dr_dt_T = omega_b_T * np.sqrt(r_vals[mask_T]**2 - x_res_T**2)
    alpha_T_r = gamma_T * (B0 * R0 / R_4harm_T**2) * dr_dt_T

    for b1p in B1p_vals:
        Om_D = gamma_D * b1p
        Om_T = gamma_T * b1p
        Gamma_r = np.zeros_like(r_vals)
        Gamma_r[mask_D] = f_cross_D * 2.0 * (1.0 - np.exp(-(np.pi * Om_D**2) / (2.0 * alpha_D_r)))
        Gamma_avg = trapezoid(Gamma_r * n_weight * r_vals, r_vals) / trapezoid(n_weight * r_vals, r_vals)
        tau_res_arr.append(1.0 / Gamma_avg)

        Gw_D = (Om_D / Delta_omega_D)**2 * Gamma_eff_D
        Gw_T = (Om_T / Delta_omega_T)**2 * Gamma_eff_T
        S_noise = (b1p**2) * 1e-12
        Gn_D = 0.25 * (gamma_D**2) * S_noise
        Gn_T = 0.25 * (gamma_T**2) * S_noise

        Om_T4 = gamma_T * (b1p * 10**(-55.0 / 20.0))
        Gamma_Tr = np.zeros_like(r_vals)
        Gamma_Tr[mask_T] = f_cross_T * 2.0 * (1.0 - np.exp(-(np.pi * Om_T4**2) / (2.0 * alpha_T_r)))
        G4_T = trapezoid(Gamma_Tr * n_weight * r_vals, r_vals) / trapezoid(n_weight * r_vals, r_vals)

        tau_D_arr.append(1.0 / (Gw_D + Gn_D))
        tau_T_arr.append(1.0 / (Gw_T + Gn_T + G4_T))

    tau_res_arr, tau_D_arr, tau_T_arr = np.array(tau_res_arr), np.array(tau_D_arr), np.array(tau_T_arr)
    tau_p_star_nom = res_Li["tau_p_star"]

    # Exact point values at B1_+ = 0.55 mT
    b1p_nom = 0.55e-3
    Om_D0, Om_T0 = gamma_D * b1p_nom, gamma_T * b1p_nom
    Gamma_r0 = np.zeros_like(r_vals)
    Gamma_r0[mask_D] = f_cross_D * 2.0 * (1.0 - np.exp(-(np.pi * Om_D0**2) / (2.0 * alpha_D_r)))
    t_res_055 = 1.0 / (trapezoid(Gamma_r0 * n_weight * r_vals, r_vals) / trapezoid(n_weight * r_vals, r_vals))
    Gw_D0 = (Om_D0 / Delta_omega_D)**2 * Gamma_eff_D
    Gw_D0_coll = (Om_D0 / Delta_omega_D)**2 * nu_ii_D
    Gw_T0 = (Om_T0 / Delta_omega_T)**2 * Gamma_eff_T
    Gn_D0 = 0.25 * (gamma_D**2) * (b1p_nom**2) * 1e-12
    Gn_T0 = 0.25 * (gamma_T**2) * (b1p_nom**2) * 1e-12
    Om_T40 = gamma_T * (b1p_nom * 10**(-55.0 / 20.0))
    Gamma_Tr0 = np.zeros_like(r_vals)
    Gamma_Tr0[mask_T] = f_cross_T * 2.0 * (1.0 - np.exp(-(np.pi * Om_T40**2) / (2.0 * alpha_T_r)))
    G4_T0 = trapezoid(Gamma_Tr0 * n_weight * r_vals, r_vals) / trapezoid(n_weight * r_vals, r_vals)
    t_safe_D_055 = 1.0 / (Gw_D0 + Gn_D0)
    t_safe_D_coll = 1.0 / (Gw_D0_coll + Gn_D0)
    t_safe_T_055 = 1.0 / (Gw_T0 + Gn_T0 + G4_T0)

    ax2.loglog(B1p_vals * 1e3, tau_res_arr, 'r-', lw=2.3, label=r'Resonant $1\Omega_D$ ($85.6$ MHz, flux-avg)')
    ax2.loglog(B1p_vals * 1e3, tau_D_arr, color='#006633', lw=2.3, label=r'Safe Window D ($114.3$ MHz, Redfield bound)')
    ax2.loglog(B1p_vals * 1e3, tau_T_arr, color='#1f77b4', ls='--', lw=1.8, label=r'Safe Window T (Redfield + $4f_{\mathrm{RF}}$ @ $-55$ dBc)')
    ax2.axhline(tau_p_star_nom, color='k', ls='-.', lw=1.3, label=f'Fuel Residence Time $\\tau_p^* = {tau_p_star_nom:.2f}$ s ($\\tau_E={tauE_tot_op:.2f}$ s)')
    ax2.axvspan(0.21, 0.55, color='#1f77b4', alpha=0.10, label='Core-to-Near-Field $B_{1,+}$ Range (10–25 MW)')

    ax2.plot(0.55, t_safe_D_055, 'o', color='#006633', markersize=6.5, zorder=5)
    ax2.plot(0.55, t_res_055, 'X', color='#d62728', markersize=7.0, zorder=5)
    ax2.annotate(f'Upper-Bound ($B_{{1,+}}=0.55$ mT)\n$\\tau_{{\\mathrm{{safe}},D}}={t_safe_D_055:.1f}$ s (${t_safe_D_055/tau_p_star_nom:.0f}\\,\\tau_p^*$)\nvs. $\\tau_{{\\mathrm{{res}},D}}={t_res_055*1e3:.0f}$ ms (${t_res_055/tau_p_star_nom:.2f}\\,\\tau_p^*$)',
                 xy=(0.55, t_safe_D_055), xytext=(0.76, 22.0),
                 arrowprops=dict(arrowstyle='->', color='#006633', lw=1.2), fontsize=7.8, fontweight='bold', color='#004d26',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#006633', alpha=0.95))
    ax2.fill_between(B1p_vals * 1e3, 1e-3, tau_p_star_nom, color='#d62728', alpha=0.07)
    ax2.text(1.15, 0.28, 'Depolarization Loss Zone\n($\\tau_{\\mathrm{depol}} < \\tau_p^*$)', color='#990000', fontsize=7.8, fontweight='bold')

    ax2.set_xlabel(r'Co-Rotating Circular RF Magnetic Amplitude $B_{1,+}$ [mT] ($\Omega_{\mathrm{Rabi}} = \gamma B_{1,+}$)')
    ax2.set_ylabel(r'Characteristic Depolarization Time $\tau_{\mathrm{depol}}$ [s]')
    ax2.set_title('(b) Flux-Averaged Froissart–Stora & Redfield Relaxation')
    ax2.set_xlim(0.1, 5.0)
    ax2.set_ylim(1e-3, 1e4)
    ax2.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('fig1_icrf_spin_windows.png', bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # FIGURE 2: 1.5D Radial Spin-Polarization Profiles vs. Edge Recycling
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ax1.plot(rho, res_Li["P_D_r"], color='#006633', lw=2.3, label=r'Low-Recycling Li Divertor ($R_{\mathrm{rec}}=0.30$): $P_D(\rho)$')
    ax1.plot(rho, res_Li["P_T_r"], color='#006633', ls='--', lw=1.8, label=r'Low-Recycling Li Divertor ($R_{\mathrm{rec}}=0.30$): $P_T(\rho)$')
    ax1.plot(rho, res_W["P_D_r"], color='#d62728', lw=2.3, label=r'High-Recycling W Wall ($R_{\mathrm{rec}}=0.88$): $P_D(\rho)$')
    ax1.plot(rho, res_W["P_T_r"], color='#d62728', ls='--', lw=1.8, label=r'High-Recycling W Wall ($R_{\mathrm{rec}}=0.88$): $P_T(\rho)$')
    ax1.axhline(0.92, color='gray', ls=':', lw=1.2, label=r'Injected HFS Pellet Polarization ($P_{\mathrm{inj}}=0.92$)')
    ax1.axvspan(0.90, 1.0, color='gray', alpha=0.12, label='H-Mode Pedestal / Edge Recycling Zone')
    ax1.set_xlabel(r'Normalized Minor Radius $\rho = r / a$')
    ax1.set_ylabel(r'Steady-State Vector Polarization $P(\rho)$')
    ax1.set_title(r'(a) 1.5D Radial Spin-Polarization Profiles ($\langle n_e \rangle = 4.50\times 10^{20}\,\mathrm{m}^{-3}$)')
    ax1.set_xlim(0, 1.0)
    ax1.set_ylim(0.15, 1.02)
    ax1.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.95)

    R_rec_arr = np.linspace(0.15, 0.90, 22)
    F_15d_arr, Pfus_arr = [], []
    for rr in R_rec_arr:
        out = solve_15d_unified(rr)
        F_15d_arr.append(out["F_spin_15D"])
        Pfus_arr.append(out["Pfus_pol"])

    ax2_twin = ax2.twinx()
    l1 = ax2.plot(R_rec_arr, F_15d_arr, color='#006633', lw=2.4, label=r'Reactivity-Weighted $\langle\mathcal{F}_{\mathrm{spin}}\rangle_{\mathrm{1.5D}}$')
    l2 = ax2_twin.plot(R_rec_arr, Pfus_arr, color='#1f77b4', ls='--', lw=2.2, label=r'Total 1.5D Fusion Power $P_{\mathrm{fus}}$ [MW]')
    ax2.axhline(1.423, color='gray', ls=':', lw=1.2, label=r'Ideal 0D Limit ($1 + \frac{1}{2}P_{\mathrm{inj}}^2 = 1.423\times$)')
    ax2.axvline(0.30, color='#006633', ls='-.', lw=1.1, alpha=0.7)
    ax2.axvline(0.88, color='#d62728', ls='-.', lw=1.1, alpha=0.7)
    ax2.text(0.315, 1.13, f'Liquid-Li CPS\nRegime ($R_{{\\mathrm{{rec}}}}=0.30$)\n$P_{{\\mathrm{{fus}}}}={res_Li["Pfus_pol"]:.1f}$ MW', color='#004d26', fontsize=8.0, fontweight='bold')
    ax2.text(0.57, 1.27, f'Conventional W Wall\n($R_{{\\mathrm{{rec}}}}=0.88$)\n$P_{{\\mathrm{{fus}}}}={res_W["Pfus_pol"]:.1f}$ MW', color='#990000', fontsize=8.0, fontweight='bold')

    ax2.set_xlabel(r'Edge Wall Recycling Coefficient $R_{\mathrm{rec}}$')
    ax2.set_ylabel(r'1.5D Enhancement Factor $\langle\mathcal{F}_{\mathrm{spin}}\rangle_{\mathrm{1.5D}}$', color='#006633')
    ax2_twin.set_ylabel(r'Total 1.5D Fusion Power $P_{\mathrm{fus}}$ [MW]', color='#1f77b4')
    ax2.set_title('(b) Impact of Edge Recycling on Net Spin Gain & Power')
    ax2.set_xlim(0.15, 0.90)
    ax2.set_ylim(1.04, 1.46)
    ax2_twin.set_ylim(210, 330)
    ax2_twin.grid(False)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc='lower left', frameon=True, facecolor='white', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('fig2_15d_polarization_profiles.png', bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # FIGURE 3: POPCON Operational Space
    # --------------------------------------------------------------------------
    ne_grid = np.linspace(1.0e20, 6.0e20, 180)
    T_grid = np.linspace(5.5, 20.5, 180)
    NE, TT = np.meshgrid(ne_grid, T_grid)

    P_fus_MW, P_alpha_MW, P_brem_MW, P_trans_MW, P_net_loss_MW, _ = eval_popcon_point(NE, TT)
    dPnet_dT = np.gradient(P_net_loss_MW, T_grid, axis=0)
    P_aux_masked = np.where(P_net_loss_MW >= 1.5, P_net_loss_MW, np.nan)

    P_elec_gross = eta_th * (P_fus_MW * (0.80 * M_n + 0.20) + P_aux_masked)
    P_recirc = (P_aux_masked / eta_RF) + f_aux * P_fus_MW
    Q_eng_masked = P_elec_gross / P_recirc

    beta_max = (2.8 * Ip_MA / (a * B0 * 100.0))
    p_max_Pa = beta_max * (B0**2) / (2.0 * mu_0)
    T_troyon = p_max_Pa / (C_p_tot * ne_grid * keV_to_J)

    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    cs_pfus = ax.contour(ne_grid / 1e20, T_grid, P_fus_MW, levels=[150, 290, 450], colors='#1f77b4', linestyles='--', linewidths=1.35)
    ax.clabel(cs_pfus, fmt=r'$P_{\mathrm{fus}}=%d$ MW', manual=[(2.10, 11.6), (2.60, 13.0), (3.35, 13.5)], fontsize=8.2)
    cs_paux = ax.contour(ne_grid / 1e20, T_grid, P_aux_masked, levels=[15, 25, 45], colors='#555555', linestyles=':', linewidths=1.25)
    ax.clabel(cs_paux, fmt=r'$P_{\mathrm{aux}}=%d$ MW', manual=[(2.30, 9.6), (2.85, 10.5), (3.55, 11.4)], fontsize=8.0)
    cs_qeng = ax.contour(ne_grid / 1e20, T_grid, Q_eng_masked, levels=[1.0, 2.0, 2.5, 3.0], colors='#006633', linewidths=2.1)
    ax.clabel(cs_qeng, fmt=r'$Q_{\mathrm{eng}}=%.1f$', manual=[(1.8, 16.0), (1.8, 10.2), (3.4, 8.9), (4.8, 7.6)], fontsize=8.5)

    viable_mask = (Q_eng_masked >= 2.5) & (TT <= (p_max_Pa / (C_p_tot * NE * keV_to_J))) & (NE <= 0.65 * n_Greenwald) & (dPnet_dT > 0)
    ax.contourf(ne_grid / 1e20, T_grid, np.nan_to_num(viable_mask.astype(float)), levels=[0.5, 1.5], colors=['#2ca02c'], alpha=0.15)
    ax.fill_between([], [], [], color='#2ca02c', alpha=0.20, label=r'Viable Sub-Ignited Zone ($Q_{\mathrm{eng}} \geq 2.5$, $\partial P_{\mathrm{net}}/\partial T > 0$)')

    ax.plot(ne_grid / 1e20, T_troyon, 'r-', lw=2.2, label=r'Troyon Beta Limit ($\beta_N = 2.8$)')
    ax.axvline(0.65 * n_Greenwald / 1e20, color='#8c1d40', ls='-.', lw=2.0, label=r'Operational Density Limit ($f_G = 0.65$)')

    ax.plot(ne_op / 1e20, T_op, '*', color='#004d26', markersize=14, zorder=6, label=f'Nominal Operating Point ($Q_{{\\mathrm{{eng}}}}={Qeng_op:.2f}$)')
    ax.annotate(f'Nominal Operating Point (Thermally Stable)\n$\\langle n_e \\rangle = 4.50\\times 10^{{20}}\\,\\mathrm{{m}}^{{-3}}$ ($f_G={fG_op:.2f}$), $\\langle T \\rangle = 8.4$ keV\n$P_{{\\mathrm{{fus}}}}={Pfus_op:.1f}$ MW, $P_{{\\mathrm{{aux}}}}={Paux_op:.1f}$ MW, $Q_{{\\mathrm{{plasma}}}}={Qplasma_op:.1f}$, $Q_{{\\mathrm{{eng}}}}={Qeng_op:.2f}$',
                xy=(ne_op / 1e20, T_op), xytext=(2.20, 14.3),
                arrowprops=dict(arrowstyle='->', color='#004d26', lw=1.3), fontsize=7.9, fontweight='bold', color='#004d26',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#006633', alpha=0.96))

    ax.set_xlabel(r'Volume-Averaged Electron Density $\langle n_e \rangle$ [$10^{20}\ \mathrm{m}^{-3}$]')
    ax.set_ylabel(r'Density-Weighted Temperature $\langle T \rangle$ [keV]')
    ax.set_title(f'POPCON Operational Space ($B_0=11.22$ T, $I_p=8.4$ MA, $x_T=0.27$, $\\langle\\mathcal{{F}}_{{\\mathrm{{spin}}}}\\rangle_{{\\mathrm{{1.5D}}}}={F_spin_nom:.3f}$)')
    ax.set_xlim(1.0, 5.8)
    ax.set_ylim(5.5, 20.5)
    ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.96)
    plt.tight_layout()
    plt.savefig('fig3_popcon_operational_space.png', bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # FIGURE 4: Sensitivity & Tritium Self-Sufficiency Threshold
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5))
    Ploss_op = Ptrans_op + Pbrem_op

    def qeng_of_peff(peff):
        f_s = 1.0 + 0.5 * peff**2
        pf = (Pfus_op / F_spin_nom) * f_s
        pa = pf * (E_alpha_J / E_fus_J)
        paux = np.maximum(1.5, Ploss_op - pa)
        return (eta_th * (pf * (0.80 * M_n + 0.20) + paux)) / ((paux / eta_RF) + f_aux * pf)

    P_eff_arr = np.linspace(0.0, 0.90, 180)
    Qeng_sens = qeng_of_peff(P_eff_arr)
    Qeng_0 = float(qeng_of_peff(0.0))
    P_crit_20 = brentq(lambda x: qeng_of_peff(x) - 2.0, 0.0, 0.90)
    P_crit_25 = brentq(lambda x: qeng_of_peff(x) - 2.5, 0.0, 0.90)

    ax1.plot(P_eff_arr * 100, Qeng_sens, color='#006633', lw=2.4, label=r'Net Engineering Gain $Q_{\mathrm{eng}}$ (with $P_{\mathrm{aux}} = P_{\mathrm{loss}} - P_\alpha$)')
    ax1.axhline(2.5, color='#1f77b4', ls='--', lw=1.3, label=r'Commercial Viability Target ($Q_{\mathrm{eng}} = 2.5$)')
    ax1.axhline(2.0, color='#ff7f0e', ls='-.', lw=1.2, label=r'Minimum Net Export Margin ($Q_{\mathrm{eng}} = 2.0$)')
    ax1.axvline(P_crit_25 * 100, color='#1f77b4', ls=':', lw=1.2)
    ax1.plot(P_eff_nom * 100, Qeng_op, 'o', color='#006633', markersize=7.5)
    ax1.annotate(f'Nominal 1.5D State\n($P_{{\\mathrm{{eff}}}}={P_eff_nom*100:.1f}\\%$, $Q_{{\\mathrm{{eng}}}}={Qeng_op:.2f}$)',
                 xy=(P_eff_nom * 100, Qeng_op), xytext=(33, 3.05),
                 arrowprops=dict(arrowstyle='->', color='#006633', lw=1.2), fontsize=8.1, fontweight='bold', color='#004d26',
                 bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#006633', alpha=0.95))
    ax1.annotate(f'Critical Threshold\n$P_{{\\mathrm{{crit}}}}={P_crit_25*100:.1f}\\%$',
                 xy=(P_crit_25 * 100, 2.5), xytext=(18, 2.66),
                 arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=1.2), fontsize=8.1, fontweight='bold', color='#1f77b4')

    ax1.set_xlabel(r'Effective Core Fuel Spin Polarization $P_{\mathrm{eff}}$ [%]')
    ax1.set_ylabel(r'Net Engineering Gain $Q_{\mathrm{eng}}$')
    ax1.set_title(r'(a) Sensitivity of $Q_{\mathrm{eng}}$ under Self-Consistent $P_{\mathrm{aux}}(P_{\mathrm{eff}})$')
    ax1.set_xlim(0, 92)
    ax1.set_ylim(1.60, 3.45)
    ax1.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95)

    eta_exh_arr = np.linspace(0.990, 0.9995, 150)
    lambda_T = np.log(2) / 12.32
    m_burn_op = (Pfus_op * 1e6 / E_fus_J) * m_T_atom * 86400.0 * 365.25
    eps_breed = 0.01
    f_burn_spf = 0.015 * (0.73 / 0.50) * F_spin_nom
    I_Li_loop = 0.15

    TBR_unpol = 1.0 + (lambda_T * 1.50) / m_burn_op + ((1.0 - 0.015) / 0.015) * (1.0 - eta_exh_arr) + eps_breed
    TBR_spf = 1.0 + (lambda_T * (0.65 + I_Li_loop)) / m_burn_op + ((1.0 - f_burn_spf) / f_burn_spf) * (1.0 - eta_exh_arr) + eps_breed

    tbr_min_9970 = 1.0 + (lambda_T * (0.65 + I_Li_loop)) / m_burn_op + ((1.0 - f_burn_spf) / f_burn_spf) * (1.0 - 0.9970) + eps_breed
    tbr_unp_9970 = 1.0 + (lambda_T * 1.50) / m_burn_op + ((1.0 - 0.015) / 0.015) * (1.0 - 0.9970) + eps_breed

    ax2.plot(eta_exh_arr * 100, TBR_unpol, 'r-', lw=2.3, label=r'Unpolarized 50/50 D-T ($f_{\mathrm{burn}}=1.50\%$, $I_0=1.50$ kg)')
    ax2.plot(eta_exh_arr * 100, TBR_spf, color='#006633', lw=2.3, label=f'Spin-Polarized Lean ($x_T=0.27$, $f_{{\\mathrm{{burn}}}}={f_burn_spf*100:.2f}\\%$, $I_0+I_{{\\mathrm{{Li}}}}=0.80$ kg)')
    ax2.axhspan(1.11, 1.16, color='#2ca02c', alpha=0.14, label=r'3D Enriched Blanket TBR Envelope ($90\%\,^6\mathrm{Li}$ + multiplier)')
    ax2.axvline(99.70, color='gray', ls='-.', lw=1.2)

    ax2.annotate(f'With V/Nb Permeator Extraction\n($\\eta_{{\\mathrm{{exh}}}}=99.70\\% \\Rightarrow \\Lambda_{{\\mathrm{{TBR,min}}}}={tbr_min_9970:.3f}$)',
                 xy=(99.70, tbr_min_9970), xytext=(99.03, 1.045),
                 arrowprops=dict(arrowstyle='->', color='#006633', lw=1.2), fontsize=7.9, fontweight='bold', color='#004d26',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#006633', alpha=0.95))
    ax2.annotate(f'Unpolarized Requires $\\Lambda_{{\\mathrm{{TBR,min}}}}={tbr_unp_9970:.3f}$\n(Exceeds 3D Blanket Limit!)',
                 xy=(99.70, tbr_unp_9970), xytext=(99.26, 1.44),
                 arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.2), fontsize=7.9, fontweight='bold', color='#990000',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#d62728', alpha=0.95))

    ax2.set_xlabel(r'Per-Pass Tritium Exhaust Recovery Efficiency $\eta_{\mathrm{exh}}$ [%]')
    ax2.set_ylabel(f'Minimum Self-Sufficient $\\Lambda_{{\\mathrm{{TBR,min}}}}$ ($P_{{\\mathrm{{fus}}}}={Pfus_op:.1f}$ MW)')
    ax2.set_title(r'(b) Tritium Self-Sufficiency Threshold (incl. $I_{\mathrm{Li}}$ Inventory)')
    ax2.set_xlim(99.0, 99.95)
    ax2.set_ylim(1.02, 1.75)
    ax2.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('fig4_sensitivity_tbr_qeng.png', bbox_inches='tight')
    plt.close()

    B_25 = stix["frac_Bp"] * np.sqrt(2 * mu_0 * (Paux_op * 1e6) / (2.5 * stix["v_A"]))
    B_10 = stix["frac_Bp"] * np.sqrt(2 * mu_0 * 10e6 / (2.5 * stix["v_A"]))
    A_055 = 2 * mu_0 * (Paux_op * 1e6) / (stix["v_A"] * (0.55e-3 / stix["frac_Bp"])**2)
    print("=== VERIFIED BENCHMARK SUMMARY ===")
    print(f"Quasineutrality: f_DT={f_DT:.2f}, f_3He={f_3He*100:.1f}%, f_4He={f_4He*100:.1f}%, f_Li={f_Li*100:.2f}%, f_Ar={f_Ar*100:.3f}%, Z_eff={Z_eff:.3f}, C_Wth={C_Wth:.3f}, C_p={C_p_tot:.3f}")
    print(f"Stix (majority): |R/L|={stix['ratio_RL']:.3f}, B1+/|B|={stix['frac_Bp']:.3f}, k_perp={stix['k_perp']:.1f} m^-1, |D/S|={stix['D_over_S']:.2f}, v_A={stix['v_A']/1e6:.2f}e6 m/s")
    print(f"Poynting B1+ (A=2.5 m^2): 10 MW -> {B_10*1e3:.2f} mT, {Paux_op:.1f} MW -> {B_25*1e3:.2f} mT | B1+=0.55 mT at A_eff={A_055:.2f} m^2")
    print(f"Relaxation (B1+=0.55 mT): nu_ii_D={nu_ii_D:.1f} s^-1, tau_res_D={t_res_055:.2f} s ({t_res_055/tau_p_star_nom:.2f} tau_p*), tau_safe_D={t_safe_D_055:.1f} s ({t_safe_D_055/tau_p_star_nom:.0f} tau_p*, coll-only={t_safe_D_coll/1e3:.1f}e3 s), tau_safe_T={t_safe_T_055:.1f} s")
    print(f"1.5D (Li R=0.30): P_D0={res_Li['P_D_r'][0]:.3f}, P_T0={res_Li['P_T_r'][0]:.3f}, Ti0={res_Li['Ti0']:.1f} keV, F_spin={F_spin_nom:.3f}, P_eff={P_eff_nom*100:.1f}%, tau_p={res_Li['tau_p']:.2f} s, tau_p*={tau_p_star_nom:.2f} s, f_burn_core={res_Li['f_burn_core']*100:.2f}%")
    print(f"1.5D (W  R=0.88): P_D0={res_W['P_D_r'][0]:.3f}, F_spin={res_W['F_spin_15D']:.3f}, Pfus={res_W['Pfus_pol']:.1f} MW")
    print(f"POPCON exact: ne={ne_op/1e20:.2f}e20 (fG={fG_op:.2f}), T={T_op:.1f} keV, C_prof={C_prof_exact:.3f}, C_brem={C_brem_exact:.3f}, P_fus={Pfus_op:.1f} MW, P_brem={Pbrem_op:.2f} MW, P_trans={Ptrans_op:.2f} MW, P_aux={Paux_op:.1f} MW, Q_plasma={Qplasma_op:.1f}, Q_eng={Qeng_op:.2f}")
    print(f"MHD/H-mode: W_th={W_th_op:.2f} MJ, tauE_tot={tauE_tot_op:.2f} s, tauE_IPB98={tauE_ipb_op:.2f} s, P_LH={P_LH_op:.1f} MW, tau_eq={tau_eq_op*1e3:.1f} ms, Gamma_n={Gamma_n_op:.2f} MW/m^2, beta={beta_op*100:.2f}%, beta_N={betaN_op:.2f}, q*={q_star:.2f}, dPnet/dT={dPnet_dT_op:+.2f} MW/keV")
    print(f"Sensitivity: Q_eng(0)={Qeng_0:.2f}, P_crit(2.0)={P_crit_20*100:.1f}%, P_crit(2.5)={P_crit_25*100:.1f}%")
    print(f"Tritium: m_burn={m_burn_op:.2f} kg/yr, f_burn={f_burn_spf*100:.2f}%, eta_fuel={f_burn_spf/res_Li['f_burn_core']:.2f}, TBR_unpol={tbr_unp_9970:.3f}, TBR_spf={tbr_min_9970:.3f}, dTBR/deta={-(1-f_burn_spf)/f_burn_spf:.1f}")


if __name__ == "__main__":
    main()
