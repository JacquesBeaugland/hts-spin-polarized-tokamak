# Compact HTS Tokamak with Tritium-Lean Spin-Polarized D-T Fuel: Coupled 0D/1.5D Simulation Suite

**Author:** Arnaud Mercier (Nantes, France)
**License:** MIT

Reproducible Python physics and engineering modeling suite accompanying the manuscript:

> **Arnaud Mercier**, *"Depolarization-Free ICRF Spectral Windows, 1.5D Radial Transport, and POPCON Operational Space of a Compact HTS Tokamak with Tritium-Lean Spin-Polarized D-T Fuel"* (December 2026).

## Quick Start

```bash
pip install numpy scipy matplotlib
python3 hts_spin_tokamak_sim.py
```

## Verified Benchmark Outputs
- Operating point: `<n_e> = 4.50e20 m^-3` (`f_G = 0.55`), `<T> = 8.4 keV` (`T_e = T_i`, `tau_eq = 71.4 ms`)
- ICRF spin-safe window (`114.3 MHz`, `B1_+ = 0.55 mT`): `tau_safe,D = 49.3 s` (`43 tau_p*`), `tau_safe,T = 141.3 s` vs. resonant `tau_res,D = 0.21 s`
- 1.5D transport (`R_rec = 0.30`): `<F_spin>_1.5D = 1.251` (`P_eff = 70.9%`, `tau_p* = 1.16 s`, `C_prof = 1.575`, `C_brem = 1.072`)
- POPCON & H-mode: `P_fus = 290.7 MW`, `P_aux = 24.9 MW`, `Q_plasma = 11.7`, `Q_eng = 2.76`, `beta_N = 1.81`, `q* = 2.38`, `P_trans/P_LH = 1.81`, `dP_net/dT = +9.68 MW/keV`
- Tritium fuel cycle (`x_T = 0.27`, `eta_exh = 99.70%`): `m_burn = 16.30 kg/yr`, `f_burn = 2.74%`, `Lambda_TBR,min = 1.119` (vs. `1.212` unpolarized)
