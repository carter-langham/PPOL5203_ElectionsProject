"""
03_modeling.py
Estimates econometric models and robustness checks for inflation and presidential elections:
  1. Clustered OLS (WinShare among incumbent victories, LPM for incumbent_win, OLS for prtyin)
  2. Clustered Probit (incumbent_win probability) + 1x2 parametric fit figure
  3. Leave-One-Country-Out (LOOCV) sensitivity check + beta distribution histogram
  4. Non-linear Generalized Additive Models (LinearGAM & LogisticGAM) + partial dependence curves
"""

import os
import warnings
import numpy as np
import pandas as pd
import scipy.sparse
import matplotlib.pyplot as plt
from pygam import LinearGAM, LogisticGAM, s
from utils import fit_clustered_model, fit_loocv_country

warnings.filterwarnings("ignore", category=DeprecationWarning, module="pygam")

# Compatibility shims for pyGAM on newer NumPy / SciPy versions
np.int = int
scipy.sparse.spmatrix.A = property(lambda self: self.toarray())


def plot_parametric_fits(election_years, incumbents, probit_model, output_path="output/inflation_models_1x2.png"):
    """Plot Probit win probability curve and OLS incumbent vote share line side by side."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, axs = plt.subplots(1, 2, figsize=(8, 5), layout="constrained")

    x_grid = pd.DataFrame({
        "inflation_capped_ma4": np.linspace(
            election_years["inflation_capped_ma4"].min(),
            election_years["inflation_capped_ma4"].max(),
            200,
        )
    })

    # Left: Probit probability of incumbent win
    axs[0].scatter(election_years["inflation_capped_ma4"], election_years["incumbent_win"], color="blue", s=16)
    axs[0].plot(x_grid["inflation_capped_ma4"], probit_model.predict(x_grid), color="black", linewidth=2, linestyle="--")
    axs[0].set_title("Inflation vs Incumbent Win")
    axs[0].set_xlabel("4-Year Avg Inflation %")
    axs[0].set_ylabel("Incumbent Win")

    # Right: Linear fit for incumbent vote share
    axs[1].scatter(incumbents["inflation_capped_ma4"], incumbents["WinShare"], color="red", s=16)
    slope, intercept = np.polyfit(incumbents["inflation_capped_ma4"], incumbents["WinShare"], 1)
    x_sorted = np.sort(incumbents["inflation_capped_ma4"])
    axs[1].plot(x_sorted, slope * x_sorted + intercept, color="black", linewidth=2, linestyle="--")
    axs[1].set_title("Inflation vs Incumbent Win Vote Share")
    axs[1].set_xlabel("4-Year Avg Inflation %")
    axs[1].set_ylabel("Incumbent Win Vote Share %")

    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved {output_path}")


def run_loocv_robustness(incumbents, full_sample_beta, output_path="output/leave_one_country_out.png"):
    """Run Leave-One-Country-Out sensitivity analysis using list comprehension and plot beta distribution."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    unique_countries = incumbents["country_code"].unique()
    loco_df = pd.DataFrame([fit_loocv_country(c, incumbents) for c in unique_countries])

    print("\n=== Leave-One-Country-Out (LOOCV) Robustness Summary ===")
    print(loco_df.describe().round(4))
    sig_count = (loco_df["p_value"] < 0.05).sum()
    print(f"Models significant at p < 0.05: {sig_count} / {len(loco_df)}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(loco_df["beta"], bins=15, edgecolor="black", alpha=0.75)
    ax.axvline(full_sample_beta, color="red", linestyle="--", label=f"Full Sample Beta ({full_sample_beta:.4f})")
    ax.set_title("Leave-One-Country-Out Robustness Check: Inflation Beta")
    ax.set_xlabel("Estimated Coefficient (inflation_capped_ma4)")
    ax.set_ylabel("Frequency (Number of Models)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def run_gam_models(election_years, incumbents, output_path="output/gam_curves.png"):
    """Fit LinearGAM (WinShare) and LogisticGAM (incumbent_win) and plot partial dependence curves."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    X_inc = incumbents[["inflation_capped_ma4"]].values
    y_share = incumbents["WinShare"].values
    gam_share = LinearGAM(s(0)).gridsearch(X_inc, y_share)
    print("\n=== LinearGAM Summary: Incumbent WinShare ===")
    gam_share.summary()

    X_all = election_years[["inflation_capped_ma4"]].values
    y_win = election_years["incumbent_win"].values
    gam_win = LogisticGAM(s(0)).gridsearch(X_all, y_win)
    print("\n=== LogisticGAM Summary: incumbent_win ===")
    gam_win.summary()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Vote share spline
    xx_share = gam_share.generate_X_grid(term=0)
    pdep_share, confi_share = gam_share.partial_dependence(term=0, X=xx_share, width=0.95)
    axes[0].plot(xx_share, pdep_share, color="navy", linewidth=2, label="GAM Smooth Effect")
    axes[0].plot(xx_share, confi_share, color="navy", linestyle="--", alpha=0.6, label="95% CI")
    axes[0].axhline(0, color="gray", linestyle=":", alpha=0.7)
    axes[0].set_title("GAM: Inflation vs. Incumbent Win Share")
    axes[0].set_xlabel("Inflation (4-Year Moving Average, Capped)")
    axes[0].set_ylabel("Partial Effect on Vote Share")
    axes[0].legend()

    # Panel 2: Win probability spline
    xx_win = gam_win.generate_X_grid(term=0)
    prob_win = gam_win.predict_proba(xx_win)
    axes[1].plot(xx_win, prob_win, color="darkgreen", linewidth=2, label="Predicted Win Probability")
    axes[1].set_title("GAM: Inflation vs. Incumbent Win Probability")
    axes[1].set_xlabel("Inflation (4-Year Moving Average, Capped)")
    axes[1].set_ylabel("Predicted Probability of Incumbent Win")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def main():
    os.makedirs("output", exist_ok=True)
    election_years = pd.read_csv("data/election_years_clean.csv")
    incumbents = election_years[election_years["incumbent_win"] == 1].copy()

    # 1. Clustered OLS: Incumbent vote share among incumbent victories (N=127)
    margin_model = fit_clustered_model("WinShare ~ inflation_capped_ma4", incumbents, model_type="ols")
    print("=== Model 1: OLS WinShare (Incumbent Wins) ===")
    print(margin_model.summary())

    # 2. Clustered LPM: Incumbent win binary (N=283)
    win_lpm = fit_clustered_model("incumbent_win ~ inflation_capped_ma4", election_years, model_type="ols")
    print("\n=== Model 2: LPM Incumbent Win ===")
    print(win_lpm.summary())

    # 3. Clustered Probit: Incumbent win binary (N=283)
    win_probit = fit_clustered_model("incumbent_win ~ inflation_capped_ma4", election_years, model_type="probit")
    print("\n=== Model 3: Probit Incumbent Win ===")
    print(win_probit.summary())

    # 4. Clustered OLS: Party tenure in office (N=283)
    tenure_model = fit_clustered_model("prtyin ~ inflation_capped_ma4", election_years, model_type="ols")
    print("\n=== Model 4: OLS Party Years in Office ===")
    print(tenure_model.summary())

    # 5. Parametric plots, LOOCV, and GAM non-linear checks
    plot_parametric_fits(election_years, incumbents, win_probit, output_path="output/inflation_models_1x2.png")
    run_loocv_robustness(
        incumbents,
        full_sample_beta=margin_model.params["inflation_capped_ma4"],
        output_path="output/leave_one_country_out.png",
    )
    run_gam_models(election_years, incumbents, output_path="output/gam_curves.png")


if __name__ == "__main__":
    main()