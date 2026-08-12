"""
MAT244 project: crime-media popularity model.

Solves  dP/dt = r(t) P (1 - P/K) - mu(t) P  for three media types and
produces every figure and table value used in the report.

    r(t)  = r0 + A exp(-(t-tc)^2 / (2 sigma^2)) + a sin(2 pi (t-t0) / T)
    mu(t) = mu0 + dmu [ L((t-th)/w) - L((t-th-Tsat)/woff) ],   L(x) = 1/(1+e^-x)

Writes figures to ./figures and numeric results to ./results.json
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

FIGDIR = "figures"
os.makedirs(FIGDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
# Simulation window and shock geometry. tc and sigma are shared by all three
# media types because there was one pandemic with one timeline; only the shock
# amplitude A differs between them.
T0, T1 = 2015.0, 2025.0        # simulation window (years)
TC, SIGMA = 2020.5, 0.5        # shock centre and width
TSAT, WOFF = 20.0, 2.0         # how long the raised fatigue lasts, and its decay width
T_SHIFT, W_SHIFT = 2022.0, 0.10  # date and sharpness of the permanent-shift regime change
T_WEEK = 7.0 / 365.25          # podcast release period

# One row per media type. r_new / mu_new / K_new are the Permanent-Shift values.
PARAMS = {
    "Fictional Drama": dict(
        P0_frac=1.00, r0=0.20, A=0.30, mu0=0.075, K=75.0e6,
        a_osc=0.0, mu_hyper=None,
        r_new=0.17, mu_new=0.090, K_new=75.0e6, colour="tab:blue",
    ),
    "True Crime Docuseries": dict(
        P0_frac=0.04, r0=0.80, A=1.00, mu0=0.500, K=7.5e6,
        a_osc=0.0, mu_hyper=1.1442,      # calibrated in fit_mu_hyper()
        r_new=0.60, mu_new=0.520, K_new=7.5e6, colour="tab:red",
    ),
    "True Crime Podcast": dict(
        P0_frac=0.20, r0=0.30, A=0.15, mu0=0.050, K=5.0e6,
        a_osc=0.10, mu_hyper=None,
        r_new=0.28, mu_new=0.055, K_new=5.0e6, colour="tab:green",
    ),
}
GENRES = list(PARAMS)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def logistic(x):
    """Sigmoid, clipped so large arguments do not overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


def make_model(name, regime="temporary", shock=True, fatigue=True, oscillation=True):
    """
    Build r(t), mu(t) and f(t, P) for one media type.

    regime      "temporary" keeps the baseline parameters, "permanent" blends
                them into the shifted values from 2022 onward.
    shock       set False to switch the Gaussian off (A = 0).
    fatigue     set False to switch the post-wave fatigue rise off.
    oscillation set False to switch the weekly release term off.

    Returns (r, mu, f, K, P0).
    """
    p = PARAMS[name]
    th, w = TC + SIGMA, SIGMA / 2.0          # fatigue switch is tied to the shock
    dmu = 0.0 if (p["mu_hyper"] is None or not fatigue) else p["mu_hyper"] - p["mu0"]
    a = p["a_osc"] if oscillation else 0.0
    A = p["A"] if shock else 0.0

    # Under the permanent-shift regime the baseline parameters cross over to
    # their new values through a narrow sigmoid centred on T_SHIFT.
    def blend(t):
        return logistic((t - T_SHIFT) / W_SHIFT) if regime == "permanent" else 0.0 * t

    def r0_of(t):
        lam = blend(t)
        return (1 - lam) * p["r0"] + lam * p["r_new"]

    def mu0_of(t):
        lam = blend(t)
        return (1 - lam) * p["mu0"] + lam * p["mu_new"]

    def K_of(t):
        lam = blend(t)
        return (1 - lam) * p["K"] + lam * p["K_new"]

    def r(t):
        t = np.asarray(t, float)
        return (r0_of(t)
                + A * np.exp(-((t - TC) ** 2) / (2 * SIGMA ** 2))
                + a * np.sin(2 * np.pi * (t - T0) / T_WEEK))

    def mu(t):
        t = np.asarray(t, float)
        pulse = logistic((t - th) / w) - logistic((t - th - TSAT) / WOFF)
        return mu0_of(t) + dmu * pulse

    def f(t, P):
        return r(t) * P * (1 - P / K_of(t)) - mu(t) * P

    return r, mu, f, p["K"], p["P0_frac"] * p["K"]


# ---------------------------------------------------------------------------
# Solvers
# ---------------------------------------------------------------------------
def euler(f, y0, t0, t1, h):
    """Explicit Euler, fixed step."""
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + h * f(t[i], y[i])
    return t, y


def rk4(f, y0, t0, t1, h):
    """Classical fourth-order Runge-Kutta, fixed step."""
    n = int(round((t1 - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + h / 2, y[i] + h / 2 * k1)
        k3 = f(t[i] + h / 2, y[i] + h / 2 * k2)
        k4 = f(t[i] + h, y[i] + h * k3)
        y[i + 1] = y[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


def reference(f, y0, t0, t1, max_step=T_WEEK / 8):
    """Adaptive RK45 at tight tolerances, used as the accuracy benchmark."""
    return solve_ivp(f, (t0, t1), [y0], method="RK45", rtol=1e-11, atol=1e-4,
                     dense_output=True, max_step=max_step)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def fit_mu_hyper(target_2025=0.059):
    """
    mu_hyper is the only free parameter in the model. Solve for the value that
    makes the docuseries trajectory hit its observed 2025 level.
    """
    def residual(mh):
        PARAMS["True Crime Docuseries"]["mu_hyper"] = mh
        _, _, f, K, P0 = make_model("True Crime Docuseries")
        sol = reference(f, P0, T0, T1, max_step=0.01)
        return sol.y[0, -1] / K - target_2025

    mh = brentq(residual, 0.51, 4.0, xtol=1e-9)
    PARAMS["True Crime Docuseries"]["mu_hyper"] = round(mh, 4)
    return PARAMS["True Crime Docuseries"]["mu_hyper"]


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def equilibria():
    """Persistent equilibrium P* = K(1 - mu/r) and its eigenvalue -(r - mu)."""
    out = {}
    for g in GENRES:
        p = PARAMS[g]
        Pt = p["K"] * (1 - p["mu0"] / p["r0"])
        Pp = p["K_new"] * (1 - p["mu_new"] / p["r_new"])
        out[g] = dict(P_temp=Pt, f_temp=-(p["r0"] - p["mu0"]),
                      P_perm=Pp, f_perm=-(p["r_new"] - p["mu_new"]),
                      drop_pct=100 * (Pt - Pp) / Pt)
    return out


def metrics():
    """Peak, 2025 endpoint and cumulative engagement, RK4 at a one-day step."""
    out = {}
    h = 1.0 / 365.25
    for g in GENRES:
        _, _, f, K, P0 = make_model(g)
        t, y = rk4(f, P0, T0, T1, h)
        pk = y / K
        i = int(np.argmax(pk))
        out[g] = dict(peak_PK=float(pk[i]), peak_year=float(t[i]),
                      PK_2025=float(pk[-1]),
                      engagement=float(np.trapezoid(y, t)),
                      decline_from_peak=float(100 * (1 - pk[-1] / pk[i])))
    return out


def convergence():
    """
    Global error of both solvers at six step sizes, measured against the RK45
    reference at the final time point, plus the fitted convergence orders.
    """
    _, _, f, K, P0 = make_model("True Crime Docuseries")
    ref = reference(f, P0, T0, T1, max_step=0.002)
    exact = float(ref.sol(T1)[0])

    steps = [0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]
    rows = []
    for h in steps:
        _, ye = euler(f, P0, T0, T1, h)
        _, yr = rk4(f, P0, T0, T1, h)
        rows.append((h, abs(ye[-1] - exact), abs(yr[-1] - exact)))

    h_arr = np.array([r[0] for r in rows])
    e_euler = np.array([r[1] for r in rows])
    e_rk4 = np.array([r[2] for r in rows])
    order_e = np.polyfit(np.log(h_arr), np.log(e_euler), 1)[0]
    order_r = np.polyfit(np.log(h_arr), np.log(e_rk4), 1)[0]

    # log-log plot of error against step size
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.loglog(h_arr, e_euler, "o-", c="tab:red", ms=4,
              label=f"Euler (order {order_e:.2f})")
    ax.loglog(h_arr, e_rk4, "s-", c="tab:blue", ms=4,
              label=f"RK4 (order {order_r:.2f})")
    ax.loglog(h_arr, e_euler[0] * (h_arr / h_arr[0]), ":", c="tab:red", lw=1,
              label="$O(h^1)$")
    ax.loglog(h_arr, e_rk4[0] * (h_arr / h_arr[0]) ** 4, ":", c="tab:blue", lw=1,
              label="$O(h^4)$")
    ax.set_xlabel("Step size h (years)", fontsize=8)
    ax.set_ylabel("Global error", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig3_convergence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return dict(rows=rows, order_euler=float(order_e), order_rk4=float(order_r))


def error_analysis(h=0.25):
    """
    Compare the analytic Euler bound with the true local and global error.
    The bound uses M = max|P''| built from the docuseries parameters.
    """
    p = PARAMS["True Crime Docuseries"]
    _, _, f, K, P0 = make_model("True Crime Docuseries")
    ref = reference(f, P0, T0, T1, max_step=0.002)

    L = (p["r0"] + p["A"]) + p["mu0"]                    # Lipschitz constant in P
    r_prime = (p["A"] / SIGMA) * np.exp(-0.5)            # max |r'(t)|
    M = r_prime * p["K"] / 4 + L * ((p["r0"] + p["A"]) * p["K"] / 4 + p["mu0"] * p["K"])
    bound = h ** 2 / 2 * M

    # true local truncation error: one Euler step taken from the exact solution
    t = T0 + h * np.arange(int(round((T1 - T0) / h)) + 1)
    exact = ref.sol(t)[0]
    lte = np.abs(exact[1:] - (exact[:-1] + h * f(t[:-1], exact[:-1])))

    _, ye = euler(f, P0, T0, T1, h)
    _, yr = rk4(f, P0, T0, T1, h)

    # same comparison at the one-day step used for the final runs
    h_day = 1.0 / 365.25
    _, ye_d = euler(f, P0, T0, T1, h_day)
    _, yr_d = rk4(f, P0, T0, T1, h_day)
    t_d = T0 + h_day * np.arange(len(yr_d))
    exact_d = ref.sol(t_d)[0]

    return dict(L=float(L), max_r_prime=float(r_prime), M_bound=float(M),
                lte_bound=float(bound),
                lte_true_max=float(lte.max()),
                lte_at=float(t[:-1][int(np.argmax(lte))]),
                euler_global_max=float(np.abs(ye - exact).max()),
                euler_global_at=float(t[int(np.argmax(np.abs(ye - exact)))]),
                euler_global_frac=float(np.abs(ye - exact).max() / K),
                rk4_global_max=float(np.abs(yr - exact).max()),
                euler_global_max_1day=float(np.abs(ye_d - exact_d).max()),
                rk4_global_max_1day=float(np.abs(yr_d - exact_d).max()))


def moving_equilibrium():
    """
    Displacement of the equilibrium at the shock peak, closed form
    dP*max = K mu A / (r0 (r0 + A)), checked against direct evaluation.
    """
    out = {}
    for g in GENRES:
        p = PARAMS[g]
        base = p["K"] * (1 - p["mu0"] / p["r0"])
        peak = p["K"] * (1 - p["mu0"] / (p["r0"] + p["A"]))
        closed = p["K"] * p["mu0"] * p["A"] / (p["r0"] * (p["r0"] + p["A"]))
        out[g] = dict(P_base=base, P_peak=peak,
                      dP_numeric=peak - base, dP_closed_form=closed,
                      sensitivity=p["K"] * p["mu0"] / (p["r0"] + p["A"]) ** 2)
    return out


def sigma_sweep():
    """
    Widen the shock and watch lag/tau approach 1, confirming the response lag
    is a first-order effect rather than a numerical artifact.
    """
    global SIGMA
    keep = SIGMA
    p = PARAMS["True Crime Docuseries"]
    tau = 1.0 / (p["r0"] + p["A"] - p["mu0"])
    rows = []
    for s in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
        SIGMA = s
        _, _, f, K, _ = make_model("True Crime Docuseries", fatigue=False)
        P0 = p["K"] * (1 - p["mu0"] / p["r0"])
        sol = reference(f, P0, 2000.0, 2100.0, max_step=0.05)
        tt = np.linspace(2000, 2100, 200000)
        lag = tt[int(np.argmax(sol.sol(tt)[0]))] - TC
        rows.append((s, s / tau, lag / tau))
    SIGMA = keep
    return rows


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_coefficients():
    """Figure 1: r(t) and mu(t) for each media type, one column per type."""
    t = np.linspace(T0, T1, 60000)
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 3.9), sharex=True)
    for col, g in enumerate(GENRES):
        r, mu, *_ = make_model(g)
        p = PARAMS[g]
        axes[0, col].plot(t, r(t), lw=0.7, color=p["colour"])
        axes[1, col].plot(t, mu(t), lw=1.3, color=p["colour"])
        axes[0, col].set_title(g, fontsize=8)
        axes[0, col].axhline(p["r0"], ls=":", c="grey", lw=0.8)
        axes[1, col].axhline(p["mu0"], ls=":", c="grey", lw=0.8)
        for row in (0, 1):
            axes[row, col].axvline(TC, ls="--", c="grey", lw=0.8)
            axes[row, col].tick_params(labelsize=7)
        axes[1, col].set_xlabel("Year", fontsize=8)
    axes[0, 0].set_ylabel(r"$r(t)$", fontsize=8)
    axes[1, 0].set_ylabel(r"$\mu(t)$", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig1_coefficients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_solver_comparison(h=0.25):
    """Figure 2: Euler and RK4 against the reference at a deliberately coarse step."""
    _, _, f, K, P0 = make_model("True Crime Docuseries")
    ref = reference(f, P0, T0, T1, max_step=0.005)
    te, ye = euler(f, P0, T0, T1, h)
    tr, yr = rk4(f, P0, T0, T1, h)
    tt = np.linspace(T0, T1, 4000)

    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.plot(tt, ref.sol(tt)[0] / K, "k-", lw=1.8, label="SciPy RK45 (reference)")
    ax.plot(te, ye / K, "o--", c="tab:red", ms=2.5, lw=0.7,
            label=f"Explicit Euler (h={h} yr)")
    ax.plot(tr, yr / K, "s--", c="tab:blue", ms=2.5, lw=0.7,
            label=f"RK4 (h={h} yr)")
    ax.set_xlabel("Year", fontsize=8)
    ax.set_ylabel("P(t)/K", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig2_solver_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_phase_portraits():
    """Figure 4: f(P) against P for both scenarios, marking the equilibria."""
    eq = equilibria()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, g in zip(axes, GENRES):
        p = PARAMS[g]
        P = np.linspace(0, 1.85 * p["K"] * (1 - p["mu0"] / p["r0"]), 600)
        f_temp = p["r0"] * P * (1 - P / p["K"]) - p["mu0"] * P
        f_perm = p["r_new"] * P * (1 - P / p["K_new"]) - p["mu_new"] * P
        ax.plot(P, f_temp, "-", c=p["colour"], label="Temporary-Driven f(P)")
        ax.plot(P, f_perm, "--", c=p["colour"], label="Permanent-Shift f(P)")
        ax.axhline(0, c="k", lw=0.8)
        ax.plot(0, 0, "o", c="red", ms=7, zorder=5)
        ax.plot(eq[g]["P_temp"], 0, "o", c="tab:blue", ms=7, zorder=5)
        ax.plot(eq[g]["P_perm"], 0, "D", c="orange", ms=7, zorder=5)
        ax.set_title(g, fontsize=9)
        ax.set_xlabel("P (absolute audience units)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("f(P)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig4_phase_portraits.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_multistage():
    """Figure 6: full 2015-2025 trajectories under both scenarios."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.2))
    endpoints = {}
    for ax, g in zip(axes, GENRES):
        endpoints[g] = {}
        for regime, style in [("temporary", "-"), ("permanent", "--")]:
            _, _, f, K, P0 = make_model(g, regime=regime)
            sol = reference(f, P0, T0, T1, max_step=T_WEEK / 8)
            tt = np.linspace(T0, T1, 4000)
            y = sol.sol(tt)[0] / K
            ax.plot(tt, y, style, lw=1.2, label=regime.capitalize())
            endpoints[g][regime] = float(y[-1])
        # shade the pre-COVID, COVID and post-COVID stages
        ax.axvspan(2015, 2020, color="lightblue", alpha=0.25)
        ax.axvspan(2020, 2022, color="lightcoral", alpha=0.25)
        ax.axvspan(2022, 2025, color="lightgreen", alpha=0.25)
        ax.set_title(g, fontsize=8)
        ax.set_xlabel("Year", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Normalized popularity (P/K)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig6_multistage.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return endpoints


def plot_response_lag():
    """
    Figure 7: P(t) chasing the moving equilibrium P*(t).

    The system starts at its baseline equilibrium with the post-wave fatigue
    and release-cycle terms switched off, so the Gaussian is the only forcing.
    """
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 2.8))
    tt = np.linspace(2017.0, 2027.0, 40000)
    for ax, g in zip(axes, GENRES):
        p = PARAMS[g]
        r, _, f, K, _ = make_model(g, fatigue=False, oscillation=False)
        P0 = p["K"] * (1 - p["mu0"] / p["r0"])
        sol = reference(f, P0, 2017.0, 2027.0, max_step=0.01)
        P = sol.sol(tt)[0]
        P_star = K * (1 - p["mu0"] / r(tt))
        tau = 1.0 / (p["r0"] + p["A"] - p["mu0"])
        i = int(np.argmax(P))
        lag = tt[i] - TC
        peak_star = K * (1 - p["mu0"] / (p["r0"] + p["A"]))
        realized = (P[i] - P0) / (peak_star - P0)
        out[g] = dict(tau=tau, sigma_over_tau=SIGMA / tau,
                      lag_years=float(lag), lag_months=float(lag * 12),
                      realized_pct=float(100 * realized))

        ax.plot(tt, P_star / K, "k--", lw=0.9, label="Moving target $P^*(t)$")
        ax.plot(tt, P / K, "-", c=p["colour"], lw=1.4, label="Actual $P(t)$")
        ax.axvline(TC, c="grey", lw=0.9)
        ax.axvline(tt[i], c="lightblue", ls="-.", lw=1)
        ax.set_title(f"{g}\nlag={lag * 12:.1f} mo  " + r"$\sigma/\tau$="
                     + f"{SIGMA / tau:.2f}", fontsize=7)
        ax.set_xlabel("Year", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=5)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("P/K", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIGDIR}/fig7_response_lag.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    results = {}

    # calibrate the one free parameter before anything else runs
    results["mu_hyper"] = fit_mu_hyper()

    results["equilibria"] = equilibria()
    results["metrics"] = metrics()
    results["convergence"] = convergence()
    results["error_analysis"] = error_analysis()
    results["moving_equilibrium"] = moving_equilibrium()
    results["sigma_sweep"] = sigma_sweep()

    plot_coefficients()
    plot_solver_comparison()
    plot_phase_portraits()
    results["multistage_2025"] = plot_multistage()
    results["lag"] = plot_response_lag()

    with open("results.json", "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    return results


if __name__ == "__main__":
    R = main()

    print(f"mu_hyper = {R['mu_hyper']}")
    print(f"R0 = r0/mu_hyper = {0.80 / R['mu_hyper']:.4f}\n")

    print("Equilibria (temporary -> permanent):")
    for g, e in R["equilibria"].items():
        print(f"  {g:24s} {e['P_temp']:>12,.0f} ({e['f_temp']:+.3f})"
              f" -> {e['P_perm']:>12,.0f} ({e['f_perm']:+.3f})"
              f"  drop {e['drop_pct']:.1f}%")

    print("\nSimulation metrics:")
    for g, m in R["metrics"].items():
        print(f"  {g:24s} peak {m['peak_PK']:.3f} @ {m['peak_year']:.1f}"
              f"  2025 {m['PK_2025']:.3f}  engagement {m['engagement']:.4g}"
              f"  decline {m['decline_from_peak']:.1f}%")

    c = R["convergence"]
    print(f"\nConvergence orders: Euler {c['order_euler']:.2f}, RK4 {c['order_rk4']:.2f}")
    for h, ee, er in c["rows"]:
        print(f"  h={h:<9.6f} Euler {ee:>11.4g}   RK4 {er:>11.4g}")

    e = R["error_analysis"]
    print(f"\nEuler bound at h=0.25: {e['lte_bound']:.4g}"
          f"   true max LTE: {e['lte_true_max']:.4g}"
          f"   ratio {e['lte_bound'] / e['lte_true_max']:.1f}x")
    print(f"  max global error  Euler {e['euler_global_max']:.4g}"
          f" ({e['euler_global_frac'] * 100:.2f}% of K),"
          f" RK4 {e['rk4_global_max']:.4g}")
    print(f"  at h = 1 day      Euler {e['euler_global_max_1day']:.4g},"
          f" RK4 {e['rk4_global_max_1day']:.4g}")

    print("\nResponse lag:")
    for g, v in R["lag"].items():
        print(f"  {g:24s} sigma/tau {v['sigma_over_tau']:.2f}"
              f"  lag {v['lag_months']:.1f} months"
              f"  realized {v['realized_pct']:.1f}%")

    print("\nSigma sweep (sigma, sigma/tau, lag/tau):")
    for s, sot, lot in R["sigma_sweep"]:
        print(f"  {s:>5}  {sot:>6.2f}  {lot:>6.2f}")
