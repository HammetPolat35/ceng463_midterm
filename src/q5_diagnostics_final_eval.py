import os
import time
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import (
    RANDOM_SEED, DATA_PROC_DIR, FIGURES_DIR, TABLES_DIR, ROOT_DIR
)
from utils import save_figure, save_table

MODELS_DIR = ROOT_DIR / "outputs" / "models"


def _set_single_thread(pipe):
    """Clone pipeline and set n_jobs=1 on inner estimator to avoid nested parallelism."""
    cloned = clone(pipe)
    clf = cloned.named_steps["clf"]
    if hasattr(clf, "n_jobs"):
        clf.set_params(n_jobs=1)
    return cloned


# =========================================================================
# [Q5a] 5-Fold Stratified CV Comparison across 5 Finalized Candidates
# =========================================================================
def compare_cv_candidates(all_candidates, X_train, y_train):
    """Compare 5 finalized Q2/Q4 classification candidates via 5-fold Stratified CV (Mean ± Std)."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {
        "f1_macro": "f1_macro",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
    }

    rows = []
    for name, pipe in all_candidates.items():
        est = _set_single_thread(pipe)
        res = cross_validate(est, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        f1_folds = res["test_f1_macro"]
        auc_folds = res["test_roc_auc"]
        ap_folds = res["test_pr_auc"]
        acc_folds = res["test_accuracy"]

        rows.append({
            "Candidate": name,
            "CV_Macro_F1_Mean": f1_folds.mean(),
            "CV_Macro_F1_Std": f1_folds.std(ddof=1),
            "CV_Macro_F1_Min": f1_folds.min(),
            "CV_Macro_F1_Max": f1_folds.max(),
            "CV_ROC_AUC_Mean": auc_folds.mean(),
            "CV_ROC_AUC_Std": auc_folds.std(ddof=1),
            "CV_PR_AUC_Mean": ap_folds.mean(),
            "CV_PR_AUC_Std": ap_folds.std(ddof=1),
            "CV_Accuracy_Mean": acc_folds.mean(),
            "CV_Accuracy_Std": acc_folds.std(ddof=1),
        })

    cv_df = pd.DataFrame(rows).sort_values("CV_Macro_F1_Mean", ascending=False).reset_index(drop=True)
    print("\n=== Q5a: 5-FOLD STRATIFIED CV COMPARISON (5 FINALIZED CANDIDATES) ===")
    print(cv_df[[
        "Candidate", "CV_Macro_F1_Mean", "CV_Macro_F1_Std",
        "CV_ROC_AUC_Mean", "CV_ROC_AUC_Std", "CV_PR_AUC_Mean", "CV_PR_AUC_Std"
    ]].to_string(index=False))
    save_table(cv_df, TABLES_DIR / "q5a_cv_candidates_comparison.csv")
    return cv_df


# =========================================================================
# [Q5b] Controlled Robustness Study across All 5 Finalized Candidates
# =========================================================================
def run_robustness_stress_tests(all_candidates, X_train, X_val, y_val, num_cols):
    """Evaluate validation robustness under identical perturbations across all 5 candidates."""
    train_stds = X_train[num_cols].std().replace(0, 1.0)

    # 1. Gaussian noise injection on numeric features
    noise_levels = [0.0, 0.1, 0.25, 0.5, 1.0]
    noise_rows = []
    for sigma in noise_levels:
        rng = np.random.default_rng(RANDOM_SEED)
        X_noisy = X_val.copy()
        X_noisy[num_cols] = X_noisy[num_cols].astype(float)
        if sigma > 0:
            for col in num_cols:
                X_noisy[col] = X_noisy[col] + rng.normal(0.0, sigma * train_stds[col], size=len(X_noisy))

        for name, mdl in all_candidates.items():
            y_pred = mdl.predict(X_noisy)
            y_prob = mdl.predict_proba(X_noisy)[:, 1]
            noise_rows.append({
                "Noise_Sigma": sigma,
                "Model": name,
                "Macro_F1": f1_score(y_val, y_pred, average="macro"),
                "ROC_AUC": roc_auc_score(y_val, y_prob),
            })

    noise_df = pd.DataFrame(noise_rows)
    print("\n=== Q5b-1: GAUSSIAN NOISE STRESS TEST (All 5 Candidates, Validation Set) ===")
    print(noise_df.pivot(index="Noise_Sigma", columns="Model", values="Macro_F1").to_string())

    # 2. Random missing value (MCAR) injection across all validation features
    miss_rates = [0.0, 0.05, 0.15, 0.30]
    miss_rows = []
    for rate in miss_rates:
        rng = np.random.default_rng(RANDOM_SEED + 100)
        X_miss = X_val.copy()
        X_miss[num_cols] = X_miss[num_cols].astype(float)
        if rate > 0:
            mask = rng.random(X_miss.shape) < rate
            for j, col in enumerate(X_miss.columns):
                X_miss.loc[mask[:, j], col] = np.nan

        for name, mdl in all_candidates.items():
            y_pred = mdl.predict(X_miss)
            y_prob = mdl.predict_proba(X_miss)[:, 1]
            miss_rows.append({
                "Missing_Rate": rate,
                "Model": name,
                "Macro_F1": f1_score(y_val, y_pred, average="macro"),
                "ROC_AUC": roc_auc_score(y_val, y_prob),
            })

    miss_df = pd.DataFrame(miss_rows)
    print("\n=== Q5b-2: RANDOM MISSINGNESS STRESS TEST (All 5 Candidates, Validation Set) ===")
    print(miss_df.pivot(index="Missing_Rate", columns="Model", values="Macro_F1").to_string())

    # Plot Noise & Missingness curves side-by-side
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))
    markers = ["o", "s", "^", "D", "v"]
    for name, mk in zip(all_candidates.keys(), markers):
        sub_n = noise_df[noise_df["Model"] == name]
        ax1.plot(sub_n["Noise_Sigma"], sub_n["Macro_F1"], marker=mk, lw=1.9, label=name)
        sub_m = miss_df[miss_df["Model"] == name]
        ax2.plot(sub_m["Missing_Rate"] * 100, sub_m["Macro_F1"], marker=mk, lw=1.9, label=name)

    ax1.set_xlabel("Numeric Noise Level (× Train Std)")
    ax1.set_ylabel("Validation Macro-F1")
    ax1.set_title("Robustness to Gaussian Feature Noise")
    ax1.legend(fontsize=8.0, loc="lower left")
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Injected Missing Values (%)")
    ax2.set_ylabel("Validation Macro-F1")
    ax2.set_title("Robustness to Missing Features (MCAR)")
    ax2.legend(fontsize=8.0, loc="lower left")
    ax2.grid(alpha=0.3)

    fig.suptitle("Q5b: Robustness Stress Tests Across All 5 Candidates (Validation Set)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q5b_robustness_curves.png")
    return noise_df, miss_df


# =========================================================================
# [Q5c] Paired Bootstrap Confidence Intervals on Validation Set
# =========================================================================
def paired_bootstrap_val_differences(all_candidates, X_val, y_val, n_boot=2000, seed=RANDOM_SEED):
    """Estimate 95% paired bootstrap CIs for performance differences on validation predictions.

    Sampling unit: Individual client record in bank_val.csv (N = 904), resampled with replacement.
    Number of resamples: B = 2000 paired bootstrap draws.
    """
    y_true = np.asarray(y_val)
    n = len(y_true)

    preds = {name: mdl.predict(X_val) for name, mdl in all_candidates.items()}
    probs = {name: mdl.predict_proba(X_val)[:, 1] for name, mdl in all_candidates.items()}

    pairs = [
        ("Random Forest", "Logistic Regression"),
        ("HistGradientBoosting", "Logistic Regression"),
        ("Random Forest", "Gaussian Naive Bayes"),
        ("HistGradientBoosting", "Random Forest"),
        ("Random Forest", "Decision Tree"),
        ("HistGradientBoosting", "Decision Tree"),
    ]

    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, n, size=(n_boot, n))

    rows = []
    for model_a, model_b in pairs:
        pa, pb = preds[model_a], preds[model_b]
        qa, qb = probs[model_a], probs[model_b]

        obs_df1 = f1_score(y_true, pa, average="macro") - f1_score(y_true, pb, average="macro")
        obs_dauc = roc_auc_score(y_true, qa) - roc_auc_score(y_true, qb)

        df1_boots = []
        dauc_boots = []
        for idx in boot_indices:
            yt = y_true[idx]
            if len(np.unique(yt)) < 2:
                continue
            df1_boots.append(
                f1_score(yt, pa[idx], average="macro") - f1_score(yt, pb[idx], average="macro")
            )
            dauc_boots.append(
                roc_auc_score(yt, qa[idx]) - roc_auc_score(yt, qb[idx])
            )

        df1_lo, df1_hi = np.percentile(df1_boots, [2.5, 97.5])
        dauc_lo, dauc_hi = np.percentile(dauc_boots, [2.5, 97.5])
        p_a_beats_b_f1 = float(np.mean(np.array(df1_boots) > 0))
        p_a_beats_b_auc = float(np.mean(np.array(dauc_boots) > 0))

        rows.append({
            "Model_A": model_a,
            "Model_B": model_b,
            "Sampling_Unit": f"Client record (N={n})",
            "N_Resamples": n_boot,
            "Obs_Delta_Macro_F1": obs_df1,
            "Delta_F1_95_CI_Low": df1_lo,
            "Delta_F1_95_CI_High": df1_hi,
            "F1_Excludes_Zero": "Yes" if (df1_lo > 0 or df1_hi < 0) else "No",
            "P_A_gt_B_F1": p_a_beats_b_f1,
            "Obs_Delta_ROC_AUC": obs_dauc,
            "Delta_AUC_95_CI_Low": dauc_lo,
            "Delta_AUC_95_CI_High": dauc_hi,
            "AUC_Excludes_Zero": "Yes" if (dauc_lo > 0 or dauc_hi < 0) else "No",
            "P_A_gt_B_AUC": p_a_beats_b_auc,
        })

    boot_df = pd.DataFrame(rows)
    print(f"\n=== Q5c: PAIRED BOOTSTRAP DIFFERENCE CIs ON VALIDATION SET (Unit=Client, N={n}, B={n_boot}) ===")
    print(boot_df[[
        "Model_A", "Model_B", "Obs_Delta_Macro_F1", "Delta_F1_95_CI_Low", "Delta_F1_95_CI_High",
        "F1_Excludes_Zero", "Obs_Delta_ROC_AUC", "Delta_AUC_95_CI_Low", "Delta_AUC_95_CI_High",
        "AUC_Excludes_Zero"
    ]].to_string(index=False))
    save_table(boot_df, TABLES_DIR / "q5c_paired_bootstrap_val.csv")
    return boot_df


# =========================================================================
# [Q5d] Multi-Criteria Decision Matrix & Weight Sensitivity Analysis
# =========================================================================
def run_multicriteria_selection(
    all_candidates, cv_df, noise_df, miss_df, X_train, y_train, X_val, y_val
):
    """Build 5-criterion decision matrix (with 5-seed timing) and run weight sensitivity analysis."""
    seeds = [RANDOM_SEED + i for i in range(5)]
    stab_rows = []

    for name, mdl in all_candidates.items():
        fit_times, infer_times = [], []
        for s in seeds:
            c = clone(mdl)
            clf = c.named_steps["clf"]
            if hasattr(clf, "random_state"):
                clf.set_params(random_state=s)
            t0 = time.perf_counter()
            c.fit(X_train, y_train)
            fit_times.append(time.perf_counter() - t0)

            t1 = time.perf_counter()
            c.predict(X_val)
            c.predict_proba(X_val)[:, 1]
            infer_times.append((time.perf_counter() - t1) * 1000.0)

        yp_base = mdl.predict(X_val)
        ypr_base = mdl.predict_proba(X_val)[:, 1]
        stab_rows.append({
            "Candidate": name,
            "Val_Macro_F1": f1_score(y_val, yp_base, average="macro"),
            "Val_ROC_AUC": roc_auc_score(y_val, ypr_base),
            "Val_PR_AUC": average_precision_score(y_val, ypr_base),
            "Mean_Fit_Sec": float(np.mean(fit_times)),
            "Mean_Infer_ms": float(np.mean(infer_times)),
        })

    sel_df = pd.DataFrame(stab_rows)

    interp_scores = {
        "Decision Tree": 1.00,
        "Logistic Regression": 0.85,
        "Gaussian Naive Bayes": 0.70,
        "Random Forest": 0.40,
        "HistGradientBoosting": 0.30,
    }
    simplicity_scores = {
        "Logistic Regression": 0.95,
        "Decision Tree": 0.90,
        "Gaussian Naive Bayes": 0.85,
        "Random Forest": 0.55,
        "HistGradientBoosting": 0.45,
    }

    cv_lookup = cv_df.set_index("Candidate")
    raw_mc = []
    for _, r in sel_df.iterrows():
        name = r["Candidate"]
        perf_raw = (
            cv_lookup.loc[name, "CV_Macro_F1_Mean"]
            + r["Val_Macro_F1"]
            + r["Val_ROC_AUC"]
            + r["Val_PR_AUC"]
        ) / 4.0

        n_mean = noise_df[(noise_df["Model"] == name) & (noise_df["Noise_Sigma"] > 0)]["Macro_F1"].mean()
        m_mean = miss_df[(miss_df["Model"] == name) & (miss_df["Missing_Rate"] > 0)]["Macro_F1"].mean()
        rob_raw = 0.5 * (n_mean + m_mean)

        cost_raw = np.log1p(r["Mean_Fit_Sec"] * 1000.0) + np.log1p(r["Mean_Infer_ms"])

        raw_mc.append({
            "Candidate": name,
            "Perf_Raw": perf_raw,
            "Robust_Raw": rob_raw,
            "Cost_Raw_LogMs": cost_raw,
            "Interpretability": interp_scores[name],
            "Simplicity": simplicity_scores[name],
        })

    mc_df = pd.DataFrame(raw_mc)

    def _minmax(series, higher_is_better=True):
        lo, hi = series.min(), series.max()
        if np.isclose(hi, lo):
            return pd.Series(1.0, index=series.index)
        norm = (series - lo) / (hi - lo)
        return norm if higher_is_better else (1.0 - norm)

    mc_df["S_Performance"] = _minmax(mc_df["Perf_Raw"], higher_is_better=True)
    mc_df["S_Robustness"] = _minmax(mc_df["Robust_Raw"], higher_is_better=True)
    mc_df["S_Interpretability"] = mc_df["Interpretability"]
    mc_df["S_CostEfficiency"] = _minmax(mc_df["Cost_Raw_LogMs"], higher_is_better=False)
    mc_df["S_Simplicity"] = mc_df["Simplicity"]

    weight_scenarios = {
        "Baseline (Perf-Led: 40/25/15/10/10)": {
            "S_Performance": 0.40, "S_Robustness": 0.25, "S_Interpretability": 0.15,
            "S_CostEfficiency": 0.10, "S_Simplicity": 0.10,
        },
        "Accuracy-First (60/20/5/10/5)": {
            "S_Performance": 0.60, "S_Robustness": 0.20, "S_Interpretability": 0.05,
            "S_CostEfficiency": 0.10, "S_Simplicity": 0.05,
        },
        "Robustness-Heavy (25/45/10/10/10)": {
            "S_Performance": 0.25, "S_Robustness": 0.45, "S_Interpretability": 0.10,
            "S_CostEfficiency": 0.10, "S_Simplicity": 0.10,
        },
        "Compliance/Interpretable (25/15/35/10/15)": {
            "S_Performance": 0.25, "S_Robustness": 0.15, "S_Interpretability": 0.35,
            "S_CostEfficiency": 0.10, "S_Simplicity": 0.15,
        },
        "Equal Weights (20/20/20/20/20)": {
            "S_Performance": 0.20, "S_Robustness": 0.20, "S_Interpretability": 0.20,
            "S_CostEfficiency": 0.20, "S_Simplicity": 0.20,
        },
    }

    base_w = weight_scenarios["Baseline (Perf-Led: 40/25/15/10/10)"]
    mc_df["Weighted_Score_Baseline"] = sum(mc_df[col] * w for col, w in base_w.items())
    mc_df = mc_df.sort_values("Weighted_Score_Baseline", ascending=False).reset_index(drop=True)

    print("\n=== Q5d-1: MULTI-CRITERIA SELECTION MATRIX (Normalized [0,1] Scores) ===")
    print(mc_df[[
        "Candidate", "S_Performance", "S_Robustness", "S_Interpretability",
        "S_CostEfficiency", "S_Simplicity", "Weighted_Score_Baseline"
    ]].round(4).to_string(index=False))
    save_table(mc_df, TABLES_DIR / "q5d_multicriteria_selection.csv")

    sens_rows = []
    for scen_name, wdict in weight_scenarios.items():
        scores = sum(mc_df[col] * w for col, w in wdict.items())
        order = np.argsort(-scores.values)
        winner_idx, runner_idx = int(order[0]), int(order[1])
        row = {
            "Weight_Scenario": scen_name,
            "Winner": mc_df.loc[winner_idx, "Candidate"],
            "Winner_Score": float(scores.iloc[winner_idx]),
            "Runner_Up": mc_df.loc[runner_idx, "Candidate"],
            "Runner_Up_Score": float(scores.iloc[runner_idx]),
            "Margin": float(scores.iloc[winner_idx] - scores.iloc[runner_idx]),
        }
        for i, cand in enumerate(mc_df["Candidate"]):
            row[cand] = float(scores.iloc[i])
        sens_rows.append(row)

    sens_df = pd.DataFrame(sens_rows)
    print("\n=== Q5d-2: WEIGHT SENSITIVITY ANALYSIS ===")
    print(sens_df[[
        "Weight_Scenario", "Winner", "Winner_Score", "Runner_Up", "Runner_Up_Score", "Margin"
    ]].round(4).to_string(index=False))
    save_table(sens_df, TABLES_DIR / "q5d_weight_sensitivity.csv")

    mc_winner = mc_df.loc[0, "Candidate"]
    return mc_df, sens_df, mc_winner


# =========================================================================
# [Q5e] One-Time Final Evaluation on Untouched Test Split
# =========================================================================
def bootstrap_metric_ci(y_true, y_pred, y_prob, n_boot=1000, seed=RANDOM_SEED):
    """Compute 95% bootstrap confidence intervals for Macro-F1 and ROC-AUC."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob) if y_prob is not None else None
    n = len(y_true)

    f1_boots, auc_boots = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        f1_boots.append(f1_score(yt, y_pred[idx], average="macro"))
        if y_prob is not None:
            auc_boots.append(roc_auc_score(yt, y_prob[idx]))

    f1_ci = (float(np.percentile(f1_boots, 2.5)), float(np.percentile(f1_boots, 97.5)))
    auc_ci = (
        (float(np.percentile(auc_boots, 2.5)), float(np.percentile(auc_boots, 97.5)))
        if auc_boots else (np.nan, np.nan)
    )
    return f1_ci, auc_ci


def run_final_test_evaluation(frozen_models, mc_winner, X_train, y_train, X_val, y_val):
    """ONE-TIME evaluation of all frozen candidates on the untouched test split (bank_test.csv)."""
    print("\n" + "=" * 72)
    print("UNLOCKING bank_test.csv FOR ONE-TIME FINAL EVALUATION (Q5e)")
    print(f"Pre-test Multi-Criteria Matrix Winner (Q5d): {mc_winner}")
    print("=" * 72)

    test_df = pd.read_csv(DATA_PROC_DIR / "bank_test.csv")
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)

    eval_specs = [("Dummy (Majority)", dummy)] + [
        (name, mdl) for name, mdl in frozen_models.items()
    ]

    rows = []
    test_preds = {}
    test_probs = {}

    for label, mdl in eval_specs:
        val_pred = mdl.predict(X_val)
        test_pred = mdl.predict(X_test)
        test_prob = mdl.predict_proba(X_test)[:, 1] if hasattr(mdl, "predict_proba") else None

        val_f1 = f1_score(y_val, val_pred, average="macro")
        test_f1 = f1_score(y_test, test_pred, average="macro")
        test_auc = roc_auc_score(y_test, test_prob) if test_prob is not None else np.nan
        test_ap = average_precision_score(y_test, test_prob) if test_prob is not None else np.nan
        test_brier = brier_score_loss(y_test, test_prob) if test_prob is not None else np.nan

        f1_ci, auc_ci = bootstrap_metric_ci(y_test, test_pred, test_prob, n_boot=1000, seed=RANDOM_SEED)
        rep = classification_report(
            y_test, test_pred, target_names=["no", "yes"], output_dict=True, zero_division=0
        )

        rows.append({
            "Model": f"{label} [SELECTED]" if label == mc_winner else label,
            "Val_Macro_F1": val_f1,
            "Test_Accuracy": accuracy_score(y_test, test_pred),
            "Test_Macro_F1": test_f1,
            "F1_95_CI": f"[{f1_ci[0]:.3f}, {f1_ci[1]:.3f}]",
            "Val_Minus_Test_F1": val_f1 - test_f1,
            "Test_ROC_AUC": test_auc,
            "AUC_95_CI": f"[{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]" if not np.isnan(test_auc) else "N/A",
            "Test_PR_AUC": test_ap,
            "Test_Prec_yes": rep["yes"]["precision"],
            "Test_Rec_yes": rep["yes"]["recall"],
            "Test_F1_yes": rep["yes"]["f1-score"],
            "Test_Brier": test_brier,
        })
        test_preds[label] = test_pred
        test_probs[label] = test_prob

    final_df = pd.DataFrame(rows)
    print(f"\n=== Q5e: FINAL ONE-TIME TEST SET RESULTS (bank_test.csv, N={len(y_test)}) ===")
    print(final_df[[
        "Model", "Val_Macro_F1", "Test_Macro_F1", "F1_95_CI",
        "Test_ROC_AUC", "Test_PR_AUC", "Test_F1_yes"
    ]].to_string(index=False))
    save_table(final_df, TABLES_DIR / "q5e_final_test_results.csv")

    # Final Test Summary Figure: Selected Winner Confusion Matrix + ROC & PR Curves
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5))

    cm = confusion_matrix(y_test, test_preds[mc_winner])
    ConfusionMatrixDisplay(cm, display_labels=["no (0)", "yes (1)"]).plot(
        ax=axes[0], colorbar=False, cmap="Blues", values_format="d"
    )
    axes[0].set_title(f"Test Confusion Matrix\nSelected: {mc_winner}", fontsize=9.8, weight="bold")

    for name in frozen_models.keys():
        pr = test_probs[name]
        lw = 2.4 if name == mc_winner else 1.5
        fpr, tpr, _ = roc_curve(y_test, pr)
        axes[1].plot(fpr, tpr, lw=lw, label=f"{name} (AUC={roc_auc_score(y_test, pr):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, pr)
        axes[2].plot(rec, prec, lw=lw, label=f"{name} (AP={average_precision_score(y_test, pr):.3f})")

    axes[1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("Final Test ROC Curve", fontsize=10, weight="bold")
    axes[1].legend(loc="lower right", fontsize=8)
    axes[1].grid(alpha=0.3)

    axes[2].axhline(y_test.mean(), color="k", linestyle="--", lw=1, alpha=0.6, label=f"No-Skill ({y_test.mean():.3f})")
    axes[2].set_xlabel("Recall")
    axes[2].set_ylabel("Precision")
    axes[2].set_title("Final Test PR Curve", fontsize=10, weight="bold")
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.suptitle("Q5e: Final Locked Test Set Evaluation (Bank Marketing)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q5e_final_test_summary.png")

    joblib.dump(
        {"model": frozen_models[mc_winner], "name": mc_winner},
        MODELS_DIR / "q5_final_winner.joblib",
    )
    print(f"\nQ5 tamamlandı. Final kazanan kaydedildi: {MODELS_DIR / 'q5_final_winner.joblib'}")


def main():
    train_df = pd.read_csv(DATA_PROC_DIR / "bank_train.csv")
    val_df = pd.read_csv(DATA_PROC_DIR / "bank_val.csv")

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target"]), val_df["target"]
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    # Load 5 finalized Q2 & Q4 candidates (Linear, Probabilistic, Tree, Bagging, Boosting)
    frozen_models = {
        "Logistic Regression": joblib.load(MODELS_DIR / "q2_logreg.joblib"),
        "Gaussian Naive Bayes": joblib.load(MODELS_DIR / "q2_nb.joblib"),
        "Decision Tree": joblib.load(MODELS_DIR / "q4_dt.joblib"),
        "Random Forest": joblib.load(MODELS_DIR / "q4_rf.joblib"),
        "HistGradientBoosting": joblib.load(MODELS_DIR / "q4_hgb.joblib"),
    }

    # Q5a: 5-Fold Stratified CV across all 5 candidates
    cv_df = compare_cv_candidates(frozen_models, X_train, y_train)

    # Q5b: Controlled Robustness Stress Tests (Validation Set)
    noise_df, miss_df = run_robustness_stress_tests(
        frozen_models, X_train, X_val, y_val, num_cols
    )

    # Q5c: Paired Bootstrap Difference CIs on Validation Set
    paired_bootstrap_val_differences(frozen_models, X_val, y_val, n_boot=2000, seed=RANDOM_SEED)

    # Q5d: 5-Criterion Selection Matrix & Weight Sensitivity Analysis
    _, _, mc_winner = run_multicriteria_selection(
        frozen_models, cv_df, noise_df, miss_df, X_train, y_train, X_val, y_val
    )

    # Q5e: One-time final evaluation on untouched bank_test.csv
    run_final_test_evaluation(frozen_models, mc_winner, X_train, y_train, X_val, y_val)


if __name__ == "__main__":
    main()