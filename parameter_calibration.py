"""
Parameter calibration for the MAT244 crime-media model.

Two parameters are not read directly off the data:

  A          the shock amplitude for each media type, recovered in closed form
             from the reported peak equilibrium P*_peak
  mu_hyper   the post-wave fatigue rate for docuseries, the single free
             parameter in the model, solved numerically
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

TC, SIGMA = 2020.5, 0.5        # shock centre and width
TH, W = TC + SIGMA, SIGMA / 2  # fatigue switch, tied to the shock
T0, T1 = 2015.0, 2025.0


# ---------------------------------------------------------------------------
# Shock amplitude
# ---------------------------------------------------------------------------
def shock_amplitude(K, mu0, r0, P_peak):
    """
    At the shock peak the equilibrium sits at P*_peak = K(1 - mu / (r0 + A)).
    Rearranging for A recovers the amplitude from a reported peak equilibrium.
    """
    return mu0 / (1.0 - P_peak / K) - r0


# ---------------------------------------------------------------------------
# Post-wave fatigue rate
# ---------------------------------------------------------------------------
def docuseries_trajectory(mu_hyper, r0=0.80, mu0=0.50, K=7.5e6, A=1.00,
                          P0_frac=0.04, t_end=T1):
    """Integrate the docuseries model for a trial value of mu_hyper."""
    def r(t):
        return r0 + A * np.exp(-((t - TC) ** 2) / (2 * SIGMA ** 2))

    def mu(t):
        # smooth switch from mu0 up to mu_hyper, centred on TH
        return mu0 + (mu_hyper - mu0) / (1.0 + np.exp(-(t - TH) / W))

    def f(t, P):
        return r(t) * P * (1 - P / K) - mu(t) * P

    return solve_ivp(f, (T0, t_end), [P0_frac * K], rtol=1e-10, atol=1e-6,
                     dense_output=True, max_step=0.01)


def fit_mu_hyper(target_2025=0.059, K=7.5e6):
    """Solve for the mu_hyper that reproduces the observed 2025 level."""
    def residual(mh):
        return docuseries_trajectory(mh).y[0, -1] / K - target_2025

    return brentq(residual, 0.51, 4.0, xtol=1e-8)


if __name__ == "__main__":
    # A recovered from the peak equilibria reported for each media type
    print("Shock amplitudes from P*_peak:")
    for name, K, mu0, r0, peak in [
        ("Fictional Drama",       75.0e6, 0.075, 0.20, 63_750_000),
        ("True Crime Docuseries",  7.5e6, 0.500, 0.80,  5_416_667),
        ("True Crime Podcast",     5.0e6, 0.050, 0.30,  4_444_444),
    ]:
        print(f"  {name:24s} A = {shock_amplitude(K, mu0, r0, peak):.4f}")

    # mu_hyper solved against the observed 2025 docuseries level
    mu_hyper = fit_mu_hyper()
    print(f"\nmu_hyper = {mu_hyper:.4f}")
    print(f"R0 = r0 / mu_hyper = {0.80 / mu_hyper:.4f}  (< 1, so popularity declines)")

    # summarise the resulting trajectory
    sol = docuseries_trajectory(mu_hyper)
    t = np.linspace(T0, T1, 200001)
    pk = sol.sol(t)[0] / 7.5e6
    i = int(np.argmax(pk))
    print(f"\nResulting docuseries trajectory:")
    print(f"  peak P/K   = {pk[i]:.4f} at t = {t[i]:.2f}")
    print(f"  P/K @ 2020 = {float(sol.sol(2020.0)[0]) / 7.5e6:.4f}")
    print(f"  P/K @ 2025 = {pk[-1]:.4f}")
    print(f"  decline from peak = {100 * (1 - pk[-1] / pk[i]):.1f}%")
