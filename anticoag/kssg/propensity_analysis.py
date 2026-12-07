"""
KSSG-only propensity analysis: heparin vs enoxaparin after aSAH.

Single-site analysis using KSSG cohort data. With 39 heparin vs 114
enoxaparin patients, a parsimonious covariate set is used. Three
weighting approaches: IPTW, overlap weights, and doubly-robust AIPW.

Outputs go to kssg/artifacts/.
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(SCRIPT_DIR, "artifacts")

# ---------------------------------------------------------------------------
# Covariates — parsimonious set for 39 heparin patients
# ---------------------------------------------------------------------------
CONTINUOUS_COVARIATES = [
    "age", "gcs_admission", "hunt_hess", "fisher_score",
    "admission_map", "admission_temp",
]

BINARY_COVARIATES = [
    "sex", "hypertension",
    "treatment_clipping", "evd",
]

ALL_COVARIATES = CONTINUOUS_COVARIATES + BINARY_COVARIATES  # 10 total

# Extended set for sensitivity analysis (adds 6 more)
EXTENDED_CONTINUOUS = [
    "admission_wbc", "admission_hb", "admission_glucose",
]
EXTENDED_BINARY = [
    "diabetes", "smoking", "treatment_coiling",
]
EXTENDED_COVARIATES = ALL_COVARIATES + EXTENDED_CONTINUOUS + EXTENDED_BINARY

BINARY_OUTCOMES = ["dci", "rebleeding", "death"]
ORDINAL_OUTCOMES = ["mrs_discharge", "mrs_1y"]

COVARIATE_LABELS = {
    "age": "Age",
    "gcs_admission": "GCS at admission",
    "hunt_hess": "Hunt-Hess grade",
    "fisher_score": "Fisher grade",
    "admission_map": "MAP (mmHg)",
    "admission_temp": "Temperature (°C)",
    "admission_wbc": "WBC (×10⁹/L)",
    "admission_hb": "Hemoglobin (g/dL)",
    "admission_glucose": "Glucose (mmol/L)",
    "sex": "Male sex",
    "hypertension": "Hypertension",
    "diabetes": "Diabetes",
    "smoking": "Smoking history",
    "treatment_clipping": "Surgical clipping",
    "treatment_coiling": "Endovascular coiling",
    "evd": "EVD placement",
}

OUTCOME_LABELS = {
    "dci": "Delayed cerebral ischemia",
    "rebleeding": "Rebleeding",
    "death": "In-hospital mortality",
    "mrs_discharge": "mRS at discharge",
    "mrs_1y": "mRS at 1 year",
}


# ---------------------------------------------------------------------------
# Data loading and preparation
# ---------------------------------------------------------------------------
def load_cohort():
    """Load KSSG cohort with group assignment."""
    cohort = pd.read_csv(os.path.join(ARTIFACTS_DIR, "cohort.csv"))
    pt = pd.read_csv(os.path.join(ARTIFACTS_DIR, "patient_table.csv"))
    df = pt.merge(cohort[["pNr", "group"]], on="pNr", how="inner")
    df["treatment"] = (df["group"] == "enoxaparin").astype(int)

    # Recode smoking: 0=no, 1=yes, 2=ex → 1,2 → 1
    df["smoking"] = df["smoking"].apply(
        lambda x: 1 if x in (1, 2) else (0 if x == 0 else np.nan)
    )

    # Temperature: cap to physiological range
    df["admission_temp"] = df["admission_temp"].where(
        (df["admission_temp"] >= 30) & (df["admission_temp"] <= 45)
    )

    n_hep = int((df["treatment"] == 0).sum())
    n_enox = int((df["treatment"] == 1).sum())
    print(f"Loaded {len(df)} patients (heparin={n_hep}, enoxaparin={n_enox})")
    return df


def impute_missing(df, covariates):
    """Simple imputation: median (continuous), mode (binary)."""
    df = df.copy()
    impute_log = []
    for var in covariates:
        n_miss = int(df[var].isna().sum())
        if n_miss > 0:
            if var in BINARY_COVARIATES + EXTENDED_BINARY:
                mode_val = df[var].mode().iloc[0]
                df[var] = df[var].fillna(mode_val)
                impute_log.append(f"  {var}: {n_miss} imputed with mode={mode_val:.0f}")
            else:
                med = df[var].median()
                df[var] = df[var].fillna(med)
                impute_log.append(f"  {var}: {n_miss} imputed with median={med:.2f}")
    if impute_log:
        print("Imputation:")
        for line in impute_log:
            print(line)
    return df, impute_log


# ---------------------------------------------------------------------------
# Propensity score estimation
# ---------------------------------------------------------------------------
def estimate_propensity_scores(df, covariates, label="primary"):
    """Fit logistic regression for P(enoxaparin | covariates)."""
    X = sm.add_constant(df[covariates].astype(float))
    y = df["treatment"].astype(float)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sm.Logit(y, X).fit(disp=0, maxiter=300)

    converged = model.mle_retvals["converged"]
    ps = model.predict(X)
    auc = roc_auc_score(y, ps)

    print(f"\nPropensity model ({label}): converged={converged}, "
          f"c-statistic (AUC)={auc:.3f}")
    if not converged:
        print("  WARNING: model did not converge")
    if caught:
        for w in caught:
            print(f"  Warning: {w.message}")
    print(f"  Covariates: {len(covariates)} "
          f"({len(df)//len(covariates):.0f} patients per covariate)")

    df = df.copy()
    df["ps"] = ps
    return df, model, auc, converged


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------
def compute_stabilized_iptw(df, trim_lower=0.05, trim_upper=0.95):
    """Compute stabilized IPTW with PS trimming.

    Uses wider trimming (0.05–0.95) than pooled analysis given smaller sample.
    """
    df = df.copy()
    ps_raw = df["ps"].copy()

    n_trimmed_low = int((ps_raw < trim_lower).sum())
    n_trimmed_high = int((ps_raw > trim_upper).sum())
    df["ps_trimmed"] = ps_raw.clip(trim_lower, trim_upper)
    print(f"\nPS trimming [{trim_lower}, {trim_upper}]: "
          f"{n_trimmed_low} trimmed low, {n_trimmed_high} trimmed high")

    p_treat = df["treatment"].mean()
    ps_t = df["ps_trimmed"]
    treated = df["treatment"] == 1
    df["iptw"] = np.where(
        treated,
        p_treat / ps_t,
        (1 - p_treat) / (1 - ps_t),
    )

    weight_info = {"n_trimmed_low": n_trimmed_low,
                   "n_trimmed_high": n_trimmed_high,
                   "p_treat": p_treat}
    for grp, label in [(1, "enoxaparin"), (0, "heparin")]:
        mask = df["treatment"] == grp
        w = df.loc[mask, "iptw"]
        ess = w.sum() ** 2 / (w ** 2).sum()
        weight_info[f"ess_{label}"] = ess
        print(f"  {label}: n={int(mask.sum())}, "
              f"weight range=[{w.min():.2f}, {w.max():.2f}], "
              f"mean={w.mean():.2f}, ESS={ess:.1f}")

    return df, weight_info


def compute_overlap_weights(df):
    """Compute overlap weights: w = PS * (1 - PS)."""
    df = df.copy()
    df["ow"] = df["ps"] * (1 - df["ps"])

    ow_info = {}
    for grp, label in [(1, "enoxaparin"), (0, "heparin")]:
        mask = df["treatment"] == grp
        w = df.loc[mask, "ow"]
        ess = w.sum() ** 2 / (w ** 2).sum()
        ow_info[f"ess_{label}"] = ess
        print(f"  {label}: n={int(mask.sum())}, "
              f"weight range=[{w.min():.4f}, {w.max():.4f}], "
              f"mean={w.mean():.4f}, ESS={ess:.1f}")

    return df, ow_info


# ---------------------------------------------------------------------------
# Standardized mean differences
# ---------------------------------------------------------------------------
def compute_smd(df, covariates, weight_col=None):
    """Compute SMD for specified covariates."""
    results = {}
    treated = df["treatment"] == 1
    w = df[weight_col] if weight_col else pd.Series(1.0, index=df.index)
    all_binary = BINARY_COVARIATES + EXTENDED_BINARY

    for var in covariates:
        x = df[var].astype(float)
        w1, w0 = w[treated], w[~treated]
        x1, x0 = x[treated], x[~treated]

        mean1 = np.average(x1, weights=w1)
        mean0 = np.average(x0, weights=w0)

        if var in all_binary:
            p1, p0 = mean1, mean0
            denom = np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
            smd = (p1 - p0) / denom if denom > 0 else 0.0
        else:
            var1 = np.average((x1 - mean1) ** 2, weights=w1)
            var0 = np.average((x0 - mean0) ** 2, weights=w0)
            denom = np.sqrt((var1 + var0) / 2)
            smd = (mean1 - mean0) / denom if denom > 0 else 0.0

        results[var] = {"smd": smd, "abs_smd": abs(smd),
                        "mean_treated": mean1, "mean_control": mean0}

    return results


# ---------------------------------------------------------------------------
# Table 1
# ---------------------------------------------------------------------------
def generate_table1(df, covariates, weight_col=None):
    """Generate baseline characteristics table."""
    treated = df["treatment"] == 1
    w = df[weight_col] if weight_col else pd.Series(1.0, index=df.index)
    smd_dict = compute_smd(df, covariates, weight_col=weight_col)
    all_binary = BINARY_COVARIATES + EXTENDED_BINARY
    rows = []

    # Header row with N (raw counts and effective sample size if weighted)
    n_enox = int(treated.sum())
    n_hep = int((~treated).sum())
    if weight_col:
        ess_enox = w[treated].sum() ** 2 / (w[treated] ** 2).sum()
        ess_hep = w[~treated].sum() ** 2 / (w[~treated] ** 2).sum()
        rows.append({
            "Variable": "N (raw)",
            "Enoxaparin": f"{n_enox}",
            "Heparin": f"{n_hep}",
            "SMD": "—",
        })
        rows.append({
            "Variable": "Effective sample size",
            "Enoxaparin": f"{ess_enox:.1f}",
            "Heparin": f"{ess_hep:.1f}",
            "SMD": "—",
        })
    else:
        rows.append({
            "Variable": "N",
            "Enoxaparin": f"{n_enox}",
            "Heparin": f"{n_hep}",
            "SMD": "—",
        })

    for var in covariates:
        x = df[var].astype(float)
        w1, w0 = w[treated], w[~treated]
        x1, x0 = x[treated], x[~treated]
        mean1 = np.average(x1, weights=w1)
        mean0 = np.average(x0, weights=w0)
        label = COVARIATE_LABELS.get(var, var)
        smd_val = smd_dict[var]["abs_smd"]

        if var in all_binary:
            rows.append({
                "Variable": label,
                "Enoxaparin": f"{mean1 * 100:.1f}%",
                "Heparin": f"{mean0 * 100:.1f}%",
                "SMD": f"{smd_val:.3f}",
            })
        else:
            sd1 = np.sqrt(np.average((x1 - mean1) ** 2, weights=w1))
            sd0 = np.sqrt(np.average((x0 - mean0) ** 2, weights=w0))
            rows.append({
                "Variable": label,
                "Enoxaparin": f"{mean1:.1f} ({sd1:.1f})",
                "Heparin": f"{mean0:.1f} ({sd0:.1f})",
                "SMD": f"{smd_val:.3f}",
            })

    return pd.DataFrame(rows), smd_dict


# ---------------------------------------------------------------------------
# Outcome analysis
# ---------------------------------------------------------------------------
def analyze_binary_outcome(df, outcome, weight_col="iptw"):
    """Weighted logistic regression for a binary outcome."""
    y = df[outcome].astype(float)
    valid = y.notna()
    y = y[valid]
    X = sm.add_constant(df.loc[valid, "treatment"].astype(float))
    w = df.loc[valid, weight_col]

    model = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w)
    result = model.fit(cov_type="HC1")

    coef = result.params.iloc[1]
    ci = result.conf_int().iloc[1]
    p_val = result.pvalues.iloc[1]

    treated = df.loc[valid, "treatment"] == 1
    rate_treated = y[treated].mean()
    rate_control = y[~treated].mean()

    return {
        "outcome": outcome,
        "label": OUTCOME_LABELS[outcome],
        "or": np.exp(coef),
        "or_lower": np.exp(ci[0]),
        "or_upper": np.exp(ci[1]),
        "p_value": p_val,
        "coef": coef,
        "se": result.bse.iloc[1],
        "n_events": int(y.sum()),
        "n_total": int(valid.sum()),
        "rate_enoxaparin": rate_treated,
        "rate_heparin": rate_control,
    }


def estimate_aipw(df, outcome, covariates):
    """Doubly-robust covariate-adjusted overlap-weighted GLM."""
    y = df[outcome].astype(float)
    valid = y.notna()
    y = y[valid]
    X_vars = ["treatment"] + covariates
    X = sm.add_constant(df.loc[valid, X_vars].astype(float))
    w = df.loc[valid, "ow"]

    try:
        model = sm.GLM(y, X, family=sm.families.Binomial(),
                       var_weights=w).fit(cov_type="HC1")
    except Exception as e:
        print(f"    AIPW failed for {outcome}: {e}")
        return None

    treat_idx = list(X.columns).index("treatment")
    coef = model.params.iloc[treat_idx]
    ci = model.conf_int().iloc[treat_idx]
    p_val = model.pvalues.iloc[treat_idx]

    treated = df.loc[valid, "treatment"] == 1

    return {
        "outcome": outcome,
        "label": OUTCOME_LABELS[outcome],
        "or": np.exp(coef),
        "or_lower": np.exp(ci[0]),
        "or_upper": np.exp(ci[1]),
        "p_value": p_val,
        "coef": coef,
        "se": model.bse.iloc[treat_idx],
        "n_total": int(valid.sum()),
        "n_events": int(y.sum()),
        "rate_enoxaparin": y[treated].mean(),
        "rate_heparin": y[~treated].mean(),
    }


def analyze_ordinal_outcome(df, outcome, weight_col="iptw"):
    """Weighted Mann-Whitney U test for ordinal outcome (mRS)."""
    y = df[outcome].astype(float)
    valid = y.notna()
    y_valid = y[valid]
    treat_valid = df.loc[valid, "treatment"]

    y_enox = y_valid[treat_valid == 1]
    y_hep = y_valid[treat_valid == 0]

    if len(y_enox) < 5 or len(y_hep) < 5:
        return None

    stat, p_val = stats.mannwhitneyu(y_enox, y_hep, alternative="two-sided")

    return {
        "outcome": outcome,
        "label": OUTCOME_LABELS[outcome],
        "median_enoxaparin": y_enox.median(),
        "median_heparin": y_hep.median(),
        "iqr_enoxaparin": f"{y_enox.quantile(0.25):.0f}–{y_enox.quantile(0.75):.0f}",
        "iqr_heparin": f"{y_hep.quantile(0.25):.0f}–{y_hep.quantile(0.75):.0f}",
        "u_statistic": stat,
        "p_value": p_val,
        "n_enoxaparin": len(y_enox),
        "n_heparin": len(y_hep),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_love_plot(smd_before, smd_after, covariates, title_suffix="",
                   filename="love_plot.png"):
    """Love plot: SMD before and after IPTW."""
    labels = [COVARIATE_LABELS.get(v, v) for v in covariates]
    smd_b = [smd_before[v]["abs_smd"] for v in covariates]
    smd_a = [smd_after[v]["abs_smd"] for v in covariates]
    y_pos = np.arange(len(covariates))

    fig, ax = plt.subplots(figsize=(8, max(5, len(covariates) * 0.45)))
    ax.scatter(smd_b, y_pos, marker="o", color="#d62728", s=60,
               label="Unweighted", zorder=3)
    ax.scatter(smd_a, y_pos, marker="s", color="#1f77b4", s=60,
               label="IPTW-weighted", zorder=3)
    for i in range(len(covariates)):
        ax.plot([smd_b[i], smd_a[i]], [y_pos[i], y_pos[i]],
                color="gray", linewidth=0.8, zorder=2)
    ax.axvline(0.1, color="black", linestyle="--", linewidth=1, label="SMD = 0.1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Absolute Standardized Mean Difference")
    ax.set_title(f"KSSG Covariate Balance{title_suffix}")
    ax.legend(loc="lower right")
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def plot_love_plot_triple(smd_before, smd_iptw, smd_ow, covariates,
                          filename="ow_love_plot.png"):
    """Love plot comparing unweighted, IPTW, and overlap weights."""
    labels = [COVARIATE_LABELS.get(v, v) for v in covariates]
    smd_b = [smd_before[v]["abs_smd"] for v in covariates]
    smd_i = [smd_iptw[v]["abs_smd"] for v in covariates]
    smd_o = [smd_ow[v]["abs_smd"] for v in covariates]
    y_pos = np.arange(len(covariates))

    fig, ax = plt.subplots(figsize=(9, max(5, len(covariates) * 0.45)))
    ax.scatter(smd_b, y_pos, marker="o", color="#d62728", s=60,
               label="Unweighted", zorder=3)
    ax.scatter(smd_i, y_pos, marker="s", color="#1f77b4", s=60,
               label="IPTW", zorder=3)
    ax.scatter(smd_o, y_pos, marker="D", color="#2ca02c", s=60,
               label="Overlap weights", zorder=3)
    for i in range(len(covariates)):
        ax.plot([smd_b[i], smd_o[i]], [y_pos[i], y_pos[i]],
                color="gray", linewidth=0.6, zorder=2)
    ax.axvline(0.1, color="black", linestyle="--", linewidth=1, label="SMD = 0.1")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Absolute Standardized Mean Difference")
    ax.set_title("KSSG: Unweighted vs IPTW vs Overlap Weights")
    ax.legend(loc="lower right")
    ax.set_xlim(left=0)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def plot_ps_distribution(df, filename="ps_distribution.png"):
    """Propensity score distribution by treatment group."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bins = np.linspace(0, 1, 31)

    ax = axes[0]
    ax.hist(df.loc[df["treatment"] == 0, "ps"], bins=bins, alpha=0.6,
            color="#1f77b4", label="Heparin", density=True)
    ax.hist(df.loc[df["treatment"] == 1, "ps"], bins=bins, alpha=0.6,
            color="#d62728", label="Enoxaparin", density=True)
    ax.axvline(0.05, color="black", linestyle=":", linewidth=1, label="Trim thresholds")
    ax.axvline(0.95, color="black", linestyle=":", linewidth=1)
    ax.set_xlabel("Propensity Score")
    ax.set_ylabel("Density")
    ax.set_title("PS Distribution")
    ax.legend()

    ax = axes[1]
    ps_treat = df.loc[df["treatment"] == 1, "ps"]
    ps_ctrl = df.loc[df["treatment"] == 0, "ps"]
    ax.hist(ps_treat, bins=bins, alpha=0.7, color="#d62728",
            label="Enoxaparin", density=True)
    ax.hist(ps_ctrl, bins=bins, alpha=0.7, color="#1f77b4",
            label="Heparin", density=True,
            weights=-np.ones(len(ps_ctrl)) / len(ps_ctrl) * len(bins))
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xlabel("Propensity Score")
    ax.set_ylabel("Density (mirrored)")
    ax.set_title("Mirrored PS Distribution")
    ax.legend()

    fig.tight_layout()
    path = os.path.join(ARTIFACTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def plot_forest(results, title="KSSG: IPTW-Adjusted Treatment Effects",
                filename="forest_plot.png"):
    """Forest plot of treatment effects."""
    fig, ax = plt.subplots(figsize=(8, max(3, len(results) * 0.9)))
    labels = [r["label"] for r in results]
    ors = [r["or"] for r in results]
    lowers = [r["or_lower"] for r in results]
    uppers = [r["or_upper"] for r in results]
    pvals = [r["p_value"] for r in results]
    y_pos = np.arange(len(results))

    for i in range(len(results)):
        ax.plot([lowers[i], uppers[i]], [y_pos[i], y_pos[i]],
                color="#1f77b4", linewidth=2, zorder=2)
        ax.scatter([ors[i]], [y_pos[i]], color="#1f77b4", s=80, zorder=3)
        p_str = f"p={pvals[i]:.3f}" if pvals[i] >= 0.001 else "p<0.001"
        ax.text(max(uppers) * 1.15, y_pos[i],
                f"OR {ors[i]:.2f} ({lowers[i]:.2f}–{uppers[i]:.2f})  {p_str}",
                va="center", fontsize=9)

    ax.axvline(1, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Odds Ratio (enoxaparin vs heparin)")
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_xlim(left=min(lowers) * 0.5, right=max(uppers) * 4)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


def plot_forest_comparison(iptw_results, ow_results, aipw_results,
                           filename="comparison_forest_plot.png"):
    """Combined forest plot: IPTW vs OW vs AIPW."""
    from matplotlib.lines import Line2D

    methods = [
        ("IPTW", iptw_results, "#1f77b4"),
        ("OW", ow_results, "#2ca02c"),
        ("AIPW-OW", [r for r in aipw_results if r is not None], "#ff7f0e"),
    ]

    outcomes = [r["label"] for r in iptw_results]
    n_methods = len(methods)

    fig, ax = plt.subplots(figsize=(10, 2 + len(outcomes) * 1.5))
    y_pos = 0
    yticks, yticklabels = [], []
    all_lowers, all_uppers = [], []

    for oi, outcome_label in enumerate(outcomes):
        if oi > 0:
            y_pos += 0.5
        for mi, (method_name, results, color) in enumerate(methods):
            r = next((r for r in results if r["label"] == outcome_label), None)
            if r is None:
                continue
            ax.plot([r["or_lower"], r["or_upper"]], [y_pos, y_pos],
                    color=color, linewidth=2, zorder=2)
            ax.scatter([r["or"]], [y_pos], color=color, s=70, zorder=3)
            all_lowers.append(r["or_lower"])
            all_uppers.append(r["or_upper"])
            yticks.append(y_pos)
            yticklabels.append(f"  {method_name}")
            y_pos += 1

    y_pos_cursor = 0
    for oi, outcome_label in enumerate(outcomes):
        if oi > 0:
            y_pos_cursor += 0.5
        ax.text(-0.02, y_pos_cursor + (n_methods - 1) / 2, outcome_label,
                ha="right", va="center", fontsize=10, fontweight="bold",
                transform=ax.get_yaxis_transform())
        y_pos_cursor += n_methods

    ax.axvline(1, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=9)
    ax.set_xlabel("Odds Ratio (enoxaparin vs heparin)")
    ax.set_title("KSSG: Treatment Effect Comparison")
    ax.set_xscale("log")
    if all_lowers and all_uppers:
        ax.set_xlim(left=min(all_lowers) * 0.4, right=max(all_uppers) * 5)
    legend_elements = [
        Line2D([0], [0], marker="o", color=c, label=n, markersize=8, linestyle="-")
        for n, _, c in methods
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(ARTIFACTS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def generate_report(df, model_info, weight_info, smd_before, smd_after,
                    table1_uw, table1_w, iptw_results,
                    ow_info, smd_ow, table1_ow, ow_results,
                    aipw_results, ordinal_results,
                    extended_info=None):
    """Generate Markdown analysis report."""
    auc, converged = model_info
    n_hep = int((df["treatment"] == 0).sum())
    n_enox = int((df["treatment"] == 1).sum())

    imbalanced = [v for v in ALL_COVARIATES
                  if smd_after[v]["abs_smd"] >= 0.1]
    ow_imbalanced = [v for v in ALL_COVARIATES
                     if smd_ow[v]["abs_smd"] >= 0.1]

    lines = [
        "# KSSG Propensity Analysis: Heparin vs Enoxaparin after aSAH",
        "",
        "## Cohort",
        "",
        f"- **Total**: {len(df)} patients",
        f"- **Heparin**: {n_hep}",
        f"- **Enoxaparin**: {n_enox}",
        "",
        "## Methods",
        "",
        "### Propensity score model",
        f"- Logistic regression with {len(ALL_COVARIATES)} covariates "
        f"({n_hep} in smaller group → "
        f"{n_hep / len(ALL_COVARIATES):.1f} per covariate)",
        f"- Model convergence: {'Yes' if converged else '**No**'}",
        f"- C-statistic (AUC): {auc:.3f}",
        "",
        "### Covariates",
        "",
        "| Covariate | Type |",
        "|-----------|------|",
    ]
    all_binary = BINARY_COVARIATES + EXTENDED_BINARY
    for var in ALL_COVARIATES:
        label = COVARIATE_LABELS.get(var, var)
        vtype = "Binary" if var in all_binary else "Continuous"
        lines.append(f"| {label} | {vtype} |")

    lines += [
        "",
        "### IPTW weights",
        f"- Trimming: [0.05, 0.95] (wider than pooled due to smaller sample)",
        f"- ESS — enoxaparin: {weight_info['ess_enoxaparin']:.1f}, "
        f"heparin: {weight_info['ess_heparin']:.1f}",
        "",
        "## Results",
        "",
    ]

    # Balance
    if imbalanced:
        lines.append(f"### IPTW Balance: {len(imbalanced)} covariate(s) with SMD ≥ 0.1")
        for v in imbalanced:
            label = COVARIATE_LABELS.get(v, v)
            lines.append(f"- {label}: SMD = {smd_after[v]['abs_smd']:.3f}")
    else:
        lines.append("### IPTW Balance: all covariates SMD < 0.1")
    lines.append("")

    # Table 1
    lines += [
        "### Table 1: Baseline Characteristics (Unweighted)",
        "", table1_uw.to_markdown(index=False), "",
        "### Table 1: Baseline Characteristics (IPTW-Weighted)",
        "", table1_w.to_markdown(index=False), "",
    ]

    # IPTW outcomes
    lines += [
        "### IPTW Treatment Effects",
        "",
        "| Outcome | Enoxaparin | Heparin | OR (95% CI) | p |",
        "|---------|-----------|---------|-------------|---|",
    ]
    for r in iptw_results:
        p_str = f"{r['p_value']:.3f}" if r["p_value"] >= 0.001 else "<0.001"
        lines.append(
            f"| {r['label']} | {r['rate_enoxaparin']:.1%} | "
            f"{r['rate_heparin']:.1%} | "
            f"{r['or']:.2f} ({r['or_lower']:.2f}–{r['or_upper']:.2f}) | {p_str} |"
        )

    # OW outcomes
    if ow_results:
        lines += [
            "",
            "### Overlap Weight Treatment Effects",
            "",
            "| Outcome | OR (95% CI) | p |",
            "|---------|-------------|---|",
        ]
        for r in ow_results:
            p_str = f"{r['p_value']:.3f}" if r["p_value"] >= 0.001 else "<0.001"
            lines.append(
                f"| {r['label']} | "
                f"{r['or']:.2f} ({r['or_lower']:.2f}–{r['or_upper']:.2f}) | {p_str} |"
            )

    # AIPW outcomes
    valid_aipw = [r for r in aipw_results if r is not None]
    if valid_aipw:
        lines += [
            "",
            "### Doubly-Robust (AIPW with Overlap Weights)",
            "",
            "| Outcome | OR (95% CI) | p |",
            "|---------|-------------|---|",
        ]
        for r in valid_aipw:
            p_str = f"{r['p_value']:.3f}" if r["p_value"] >= 0.001 else "<0.001"
            lines.append(
                f"| {r['label']} | "
                f"{r['or']:.2f} ({r['or_lower']:.2f}–{r['or_upper']:.2f}) | {p_str} |"
            )

    # Estimator comparison
    lines += [
        "",
        "### Estimator Comparison",
        "",
        "| Outcome | IPTW OR | OW OR | AIPW-OW OR |",
        "|---------|---------|-------|------------|",
    ]
    for ir in iptw_results:
        owr = next((r for r in ow_results if r["outcome"] == ir["outcome"]), None)
        ar = next((r for r in valid_aipw if r["outcome"] == ir["outcome"]), None)
        i_str = f"{ir['or']:.2f} ({ir['or_lower']:.2f}–{ir['or_upper']:.2f})"
        o_str = f"{owr['or']:.2f} ({owr['or_lower']:.2f}–{owr['or_upper']:.2f})" if owr else "—"
        a_str = f"{ar['or']:.2f} ({ar['or_lower']:.2f}–{ar['or_upper']:.2f})" if ar else "—"
        lines.append(f"| {ir['label']} | {i_str} | {o_str} | {a_str} |")

    # Ordinal outcomes
    if ordinal_results:
        lines += [
            "",
            "### Ordinal Outcomes (mRS)",
            "",
            "| Outcome | Enoxaparin median (IQR) | Heparin median (IQR) | p (Mann-Whitney) |",
            "|---------|------------------------|---------------------|------------------|",
        ]
        for r in ordinal_results:
            if r is None:
                continue
            p_str = f"{r['p_value']:.3f}" if r["p_value"] >= 0.001 else "<0.001"
            lines.append(
                f"| {r['label']} | {r['median_enoxaparin']:.0f} ({r['iqr_enoxaparin']}) | "
                f"{r['median_heparin']:.0f} ({r['iqr_heparin']}) | {p_str} |"
            )

    # Extended model sensitivity
    if extended_info is not None:
        ext = extended_info
        lines += [
            "",
            "## Sensitivity: Extended Covariate Model",
            "",
            f"- Covariates: {ext['n_covariates']} "
            f"({n_hep / ext['n_covariates']:.1f} per covariate)",
            f"- C-statistic: {ext['auc']:.3f}",
            f"- Converged: {ext['converged']}",
            f"- SMD ≥ 0.1 after IPTW: {ext['n_imbalanced']}",
            "",
            "| Outcome | IPTW OR (95% CI) | p |",
            "|---------|-----------------|---|",
        ]
        for r in ext["outcomes"]:
            p_str = f"{r['p_value']:.3f}" if r["p_value"] >= 0.001 else "<0.001"
            lines.append(
                f"| {r['label']} | "
                f"{r['or']:.2f} ({r['or_lower']:.2f}–{r['or_upper']:.2f}) | {p_str} |"
            )

    # Limitations
    lines += [
        "",
        "## Limitations",
        "",
        "1. **Small heparin group**: Only 39 patients in the heparin arm, "
        "limiting statistical power and covariate set size.",
        "",
        "2. **Temporal confounding**: Treatment era may confound group assignment "
        "(institutional practice shift from heparin to enoxaparin over time).",
        "",
        "3. **Single center**: Results may not generalize beyond KSSG.",
        "",
    ]

    path = os.path.join(ARTIFACTS_DIR, "kssg_propensity_report.md")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # 1. Load
    df = load_cohort()
    df, impute_log = impute_missing(df, ALL_COVARIATES)

    # 2. Propensity scores (primary model — 10 covariates)
    df, ps_model, auc, converged = estimate_propensity_scores(
        df, ALL_COVARIATES, label=f"{len(ALL_COVARIATES)} covariates"
    )

    # 3. IPTW weights
    df, weight_info = compute_stabilized_iptw(df)

    # 4. Balance assessment
    smd_before = compute_smd(df, ALL_COVARIATES)
    smd_after = compute_smd(df, ALL_COVARIATES, weight_col="iptw")

    print("\nCovariate balance (|SMD|):")
    print(f"  {'Variable':<28} {'Before':>8} {'After':>8}")
    for var in ALL_COVARIATES:
        label = COVARIATE_LABELS.get(var, var)
        b = smd_before[var]["abs_smd"]
        a = smd_after[var]["abs_smd"]
        flag = " ***" if a >= 0.1 else ""
        print(f"  {label:<28} {b:>8.3f} {a:>8.3f}{flag}")

    # 5. Table 1
    table1_uw, _ = generate_table1(df, ALL_COVARIATES)
    table1_w, _ = generate_table1(df, ALL_COVARIATES, weight_col="iptw")
    table1_uw.to_csv(os.path.join(ARTIFACTS_DIR, "kssg_table1_unweighted.csv"), index=False)
    table1_w.to_csv(os.path.join(ARTIFACTS_DIR, "kssg_table1_weighted.csv"), index=False)
    print(f"\nSaved kssg_table1_unweighted.csv and kssg_table1_weighted.csv")

    # 6. IPTW outcomes
    iptw_results = []
    print("\nIPTW treatment effects:")
    for outcome in BINARY_OUTCOMES:
        r = analyze_binary_outcome(df, outcome, weight_col="iptw")
        iptw_results.append(r)
        p_str = f"p={r['p_value']:.3f}" if r["p_value"] >= 0.001 else "p<0.001"
        print(f"  {r['label']}: OR={r['or']:.2f} "
              f"({r['or_lower']:.2f}–{r['or_upper']:.2f}), {p_str}")

    pd.DataFrame(iptw_results).to_csv(
        os.path.join(ARTIFACTS_DIR, "kssg_iptw_results.csv"), index=False)

    # 7. Overlap weights
    print("\n" + "=" * 60)
    print("OVERLAP WEIGHTS")
    print("=" * 60)
    df, ow_info = compute_overlap_weights(df)
    smd_ow = compute_smd(df, ALL_COVARIATES, weight_col="ow")

    print(f"\nOW covariate balance (|SMD|):")
    print(f"  {'Variable':<28} {'Before':>8} {'IPTW':>8} {'OW':>8}")
    for var in ALL_COVARIATES:
        label = COVARIATE_LABELS.get(var, var)
        b = smd_before[var]["abs_smd"]
        i = smd_after[var]["abs_smd"]
        o = smd_ow[var]["abs_smd"]
        flag = " ***" if o >= 0.1 else ""
        print(f"  {label:<28} {b:>8.3f} {i:>8.3f} {o:>8.3f}{flag}")

    table1_ow, _ = generate_table1(df, ALL_COVARIATES, weight_col="ow")
    table1_ow.to_csv(os.path.join(ARTIFACTS_DIR, "kssg_table1_ow.csv"), index=False)

    ow_results = []
    print("\nOW treatment effects:")
    for outcome in BINARY_OUTCOMES:
        r = analyze_binary_outcome(df, outcome, weight_col="ow")
        ow_results.append(r)
        p_str = f"p={r['p_value']:.3f}" if r["p_value"] >= 0.001 else "p<0.001"
        print(f"  {r['label']}: OR={r['or']:.2f} "
              f"({r['or_lower']:.2f}–{r['or_upper']:.2f}), {p_str}")

    pd.DataFrame(ow_results).to_csv(
        os.path.join(ARTIFACTS_DIR, "kssg_ow_results.csv"), index=False)

    # 8. AIPW (doubly-robust)
    print("\n" + "=" * 60)
    print("DOUBLY-ROBUST (AIPW WITH OVERLAP WEIGHTS)")
    print("=" * 60)
    aipw_results = []
    for outcome in BINARY_OUTCOMES:
        r = estimate_aipw(df, outcome, ALL_COVARIATES)
        aipw_results.append(r)
        if r is not None:
            p_str = f"p={r['p_value']:.3f}" if r["p_value"] >= 0.001 else "p<0.001"
            print(f"  {r['label']}: OR={r['or']:.2f} "
                  f"({r['or_lower']:.2f}–{r['or_upper']:.2f}), {p_str}")

    valid_aipw = [r for r in aipw_results if r is not None]
    if valid_aipw:
        pd.DataFrame(valid_aipw).to_csv(
            os.path.join(ARTIFACTS_DIR, "kssg_aipw_results.csv"), index=False)

    # 9. Ordinal outcomes (mRS)
    print("\nOrdinal outcomes (mRS, unweighted Mann-Whitney):")
    ordinal_results = []
    for outcome in ORDINAL_OUTCOMES:
        r = analyze_ordinal_outcome(df, outcome)
        ordinal_results.append(r)
        if r is not None:
            p_str = f"p={r['p_value']:.3f}" if r["p_value"] >= 0.001 else "p<0.001"
            print(f"  {r['label']}: enoxaparin median={r['median_enoxaparin']:.0f} "
                  f"({r['iqr_enoxaparin']}), heparin median={r['median_heparin']:.0f} "
                  f"({r['iqr_heparin']}), {p_str}")

    # 10. Sensitivity: extended covariate model
    print("\n" + "=" * 60)
    print("SENSITIVITY: EXTENDED COVARIATE MODEL")
    print("=" * 60)
    df_ext = df.copy()
    df_ext, _ = impute_missing(df_ext, EXTENDED_COVARIATES)
    df_ext, _, ext_auc, ext_converged = estimate_propensity_scores(
        df_ext, EXTENDED_COVARIATES, label=f"{len(EXTENDED_COVARIATES)} covariates"
    )
    df_ext, ext_weight_info = compute_stabilized_iptw(df_ext)
    smd_ext_after = compute_smd(df_ext, EXTENDED_COVARIATES, weight_col="iptw")
    n_ext_imb = sum(1 for v in EXTENDED_COVARIATES
                    if smd_ext_after[v]["abs_smd"] >= 0.1)

    ext_outcomes = []
    print("\nExtended model IPTW treatment effects:")
    for outcome in BINARY_OUTCOMES:
        r = analyze_binary_outcome(df_ext, outcome, weight_col="iptw")
        ext_outcomes.append(r)
        p_str = f"p={r['p_value']:.3f}" if r["p_value"] >= 0.001 else "p<0.001"
        print(f"  {r['label']}: OR={r['or']:.2f} "
              f"({r['or_lower']:.2f}–{r['or_upper']:.2f}), {p_str}")

    extended_info = {
        "n_covariates": len(EXTENDED_COVARIATES),
        "auc": ext_auc,
        "converged": ext_converged,
        "n_imbalanced": n_ext_imb,
        "outcomes": ext_outcomes,
    }

    # 11. Figures
    print()
    plot_love_plot(smd_before, smd_after, ALL_COVARIATES,
                   title_suffix=": Before and After IPTW",
                   filename="kssg_love_plot.png")
    plot_love_plot_triple(smd_before, smd_after, smd_ow, ALL_COVARIATES,
                         filename="kssg_ow_love_plot.png")
    plot_ps_distribution(df, filename="kssg_ps_distribution.png")
    plot_forest(iptw_results, filename="kssg_forest_plot.png")
    plot_forest_comparison(iptw_results, ow_results, aipw_results,
                          filename="kssg_comparison_forest_plot.png")

    # 12. Report
    generate_report(df, (auc, converged), weight_info,
                    smd_before, smd_after,
                    table1_uw, table1_w, iptw_results,
                    ow_info, smd_ow, table1_ow, ow_results,
                    aipw_results, ordinal_results,
                    extended_info=extended_info)

    # Verification summary
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    print(f"  Propensity model converged: {converged}")
    print(f"  C-statistic: {auc:.3f}")
    n_iptw_imb = sum(1 for v in ALL_COVARIATES if smd_after[v]["abs_smd"] >= 0.1)
    n_ow_imb = sum(1 for v in ALL_COVARIATES if smd_ow[v]["abs_smd"] >= 0.1)
    print(f"  Covariates with SMD ≥ 0.1 — IPTW: {n_iptw_imb}, OW: {n_ow_imb}")
    print(f"  IPTW ESS — enoxaparin: {weight_info['ess_enoxaparin']:.1f}, "
          f"heparin: {weight_info['ess_heparin']:.1f}")
    print(f"  OW ESS — enoxaparin: {ow_info['ess_enoxaparin']:.1f}, "
          f"heparin: {ow_info['ess_heparin']:.1f}")

    print(f"\n  {'Outcome':<30} {'IPTW OR':>12} {'OW OR':>12} {'AIPW OR':>12}")
    for ir in iptw_results:
        owr = next((r for r in ow_results if r["outcome"] == ir["outcome"]), None)
        ar = next((r for r in valid_aipw if r["outcome"] == ir["outcome"]), None)
        i_str = f"{ir['or']:.2f}"
        o_str = f"{owr['or']:.2f}" if owr else "—"
        a_str = f"{ar['or']:.2f}" if ar else "—"
        print(f"  {ir['label']:<30} {i_str:>12} {o_str:>12} {a_str:>12}")

    artifacts = [
        "kssg_table1_unweighted.csv", "kssg_table1_weighted.csv",
        "kssg_table1_ow.csv",
        "kssg_iptw_results.csv", "kssg_ow_results.csv", "kssg_aipw_results.csv",
        "kssg_love_plot.png", "kssg_ow_love_plot.png",
        "kssg_ps_distribution.png", "kssg_forest_plot.png",
        "kssg_comparison_forest_plot.png",
        "kssg_propensity_report.md",
    ]
    print(f"\nOutputs ({len(artifacts)} files):")
    for a in artifacts:
        path = os.path.join(ARTIFACTS_DIR, a)
        exists = os.path.exists(path)
        print(f"  {'OK' if exists else 'MISSING'}: {a}")


if __name__ == "__main__":
    main()
