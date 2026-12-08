import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

from config import (
    RANDOM_SEED, DATA_PROC_DIR, FIGURES_DIR, TABLES_DIR, ROOT_DIR
)
from utils import save_figure, save_table

MODELS_DIR = ROOT_DIR / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

#q2a q2b
def make_preprocessor(num_cols, cat_cols, num_scaler="standard"):
    """Leakage-safe preprocessor with selectable numeric transformation."""
    if num_scaler == "standard":
        scaler = StandardScaler()
    elif num_scaler == "quantile_normal":
        scaler = QuantileTransformer(
            output_distribution="normal", random_state=RANDOM_SEED
        )
    else:
        raise ValueError(f"Unknown scaler: {num_scaler}")

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scaler),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )

#q2c
def evaluate_on_validation(name, model, X_val, y_val):
    """Compute Q2c metrics on the validation set."""
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None

    report = classification_report(
        y_val, y_pred, target_names=["no", "yes"], output_dict=True, zero_division=0
    )

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_val, y_pred),
        "Macro_F1": f1_score(y_val, y_pred, average="macro"),
        "ROC_AUC": roc_auc_score(y_val, y_prob) if y_prob is not None else np.nan,
        "PR_AUC": average_precision_score(y_val, y_prob) if y_prob is not None else np.nan,
        "Prec_no": report["no"]["precision"],
        "Rec_no": report["no"]["recall"],
        "F1_no": report["no"]["f1-score"],
        "Prec_yes": report["yes"]["precision"],
        "Rec_yes": report["yes"]["recall"],
        "F1_yes": report["yes"]["f1-score"],
    }
    return metrics, y_pred, y_prob

#q2d
def random_oversample_train(X_df, y_s, seed=RANDOM_SEED):
    """Training-only random oversampling of minority class (no external library)."""
    rng = np.random.default_rng(seed)
    idx_maj = np.where(y_s.values == 0)[0]
    idx_min = np.where(y_s.values == 1)[0]
    idx_min_over = rng.choice(idx_min, size=len(idx_maj), replace=True)
    idx_all = np.concatenate([idx_maj, idx_min_over])
    rng.shuffle(idx_all)
    return X_df.iloc[idx_all].reset_index(drop=True), y_s.iloc[idx_all].reset_index(drop=True)

#q2d
def run_imbalance_study(X_train, y_train, X_val, y_val, num_cols, cat_cols, best_C):
    """Q2d: Controlled class-imbalance intervention on Logistic Regression."""
    rows = []

    # 1. Baseline (No imbalance handling)
    pipe_none = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", LogisticRegression(C=best_C, class_weight=None, max_iter=1000, random_state=RANDOM_SEED)),
    ])
    pipe_none.fit(X_train, y_train)
    m_none, _, _ = evaluate_on_validation("LogReg (Unweighted)", pipe_none, X_val, y_val)
    rows.append(m_none)

    # 2. Intervention A: Class Weights ("balanced")
    pipe_bal = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", LogisticRegression(C=best_C, class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED)),
    ])
    pipe_bal.fit(X_train, y_train)
    m_bal, _, _ = evaluate_on_validation("LogReg (class_weight='balanced')", pipe_bal, X_val, y_val)
    rows.append(m_bal)

    # 3. Intervention B: Training-only Random Oversampling
    X_tr_os, y_tr_os = random_oversample_train(X_train, y_train, seed=RANDOM_SEED)
    pipe_os = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", LogisticRegression(C=best_C, class_weight=None, max_iter=1000, random_state=RANDOM_SEED)),
    ])
    pipe_os.fit(X_tr_os, y_tr_os)
    m_os, _, _ = evaluate_on_validation("LogReg (Train-Only Oversampling)", pipe_os, X_val, y_val)
    rows.append(m_os)

    imb_df = pd.DataFrame(rows)
    print("\n=== Q2d: CLASS IMBALANCE INTERVENTION (Validation Set) ===")
    print(imb_df[["Model", "Accuracy", "Macro_F1", "Prec_yes", "Rec_yes", "F1_yes", "ROC_AUC", "PR_AUC"]].to_string(index=False))
    save_table(
        imb_df,
        TABLES_DIR / "q2_imbalance_study.csv",
        TABLES_DIR / "q2_imbalance_study.tex",
    )
    return imb_df

#q2c
def plot_confusion_matrices(preds_dict, y_val):
    """Save 2x2 grid of validation confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.0))
    for ax, (name, y_pred) in zip(axes.ravel(), preds_dict.items()):
        cm = confusion_matrix(y_val, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["no (0)", "yes (1)"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d")
        ax.set_title(name, fontsize=10, weight="bold")
    fig.suptitle("Q2c: Validation Confusion Matrices (Bank Marketing)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q2_confusion_matrices.png")

#q2c
def plot_roc_pr_curves(probs_dict, y_val):
    """Save side-by-side ROC and Precision-Recall curves on validation data."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    for name, y_prob in probs_dict.items():
        if y_prob is None:
            continue
        fpr, tpr, _ = roc_curve(y_val, y_prob)
        roc_val = roc_auc_score(y_val, y_prob)
        ax1.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={roc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_val, y_prob)
        pr_val = average_precision_score(y_val, y_prob)
        ax2.plot(rec, prec, lw=1.8, label=f"{name} (AP={pr_val:.3f})")

    ax1.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.set_title("Validation ROC Curve")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(alpha=0.3)

    baseline_pos = y_val.mean()
    ax2.axhline(baseline_pos, color="k", linestyle="--", lw=1, alpha=0.6, label=f"No-Skill ({baseline_pos:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_title("Validation Precision-Recall Curve")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.3)

    fig.suptitle("Q2c: ROC and PR Curves on Validation Set", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q2_roc_pr_curves.png")

#q2e
def extract_error_analysis(model_name, model, X_val, y_val, n_per_type=6):
    """Q2e: Extract at least 10 misclassified validation examples (FP + FN)."""
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]

    err_df = X_val.copy().reset_index(drop=True)
    err_df["true_y"] = y_val.values
    err_df["pred_y"] = y_pred
    err_df["prob_yes"] = np.round(y_prob, 4)

    # High-confidence False Positives (true=0, pred=1, highest prob_yes)
    fps = err_df[(err_df["true_y"] == 0) & (err_df["pred_y"] == 1)].sort_values(
        "prob_yes", ascending=False
    ).head(n_per_type).copy()
    fps["error_type"] = "FP (High-Conf)"

    # High-confidence False Negatives (true=1, pred=0, lowest prob_yes)
    fns = err_df[(err_df["true_y"] == 1) & (err_df["pred_y"] == 0)].sort_values(
        "prob_yes", ascending=True
    ).head(n_per_type).copy()
    fns["error_type"] = "FN (High-Conf)"

    sample_err = pd.concat([fps, fns], ignore_index=True)
    print(f"\n=== Q2e: ERROR ANALYSIS ({model_name} — {len(sample_err)} Misclassified Val Examples) ===")
    cols_preview = [
        "error_type", "true_y", "pred_y", "prob_yes",
        "age", "job", "balance", "housing", "contact", "month", "campaign", "poutcome"
    ]
    print(sample_err[cols_preview].to_string(index=False))

    save_table(
        sample_err,
        TABLES_DIR / "q2_misclassified_val_examples.csv",
        TABLES_DIR / "q2_misclassified_val_examples.tex",
    )
    return sample_err


def main():
    train_df = pd.read_csv(DATA_PROC_DIR / "bank_train.csv")
    val_df = pd.read_csv(DATA_PROC_DIR / "bank_val.csv")

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target"]), val_df["target"]

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 1. Majority-Class Dummy Baseline
    dummy = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", DummyClassifier(strategy="most_frequent")),
    ])
    dummy.fit(X_train, y_train)

    # 2. Logistic Regression (Tune C and class_weight)
    logreg_pipe = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])
    logreg_grid = {
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }
    logreg_gs = GridSearchCV(
        logreg_pipe, logreg_grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True
    )
    logreg_gs.fit(X_train, y_train)

    # 3. Naive Bayes (Tune var_smoothing + numeric representation: Standard vs QuantileNormal)
    nb_pipe = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", GaussianNB()),
    ])
    nb_grid = {
        "prep": [
            make_preprocessor(num_cols, cat_cols, "standard"),
            make_preprocessor(num_cols, cat_cols, "quantile_normal"),
        ],
        "clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1, 1.0],
    }
    nb_gs = GridSearchCV(
        nb_pipe, nb_grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True
    )
    nb_gs.fit(X_train, y_train)

    # 4. k-Nearest Neighbors (Tune n_neighbors and weights)
    knn_pipe = Pipeline([
        ("prep", make_preprocessor(num_cols, cat_cols, "standard")),
        ("clf", KNeighborsClassifier()),
    ])
    knn_grid = {
        "clf__n_neighbors": [3, 5, 11, 21, 35],
        "clf__weights": ["uniform", "distance"],
    }
    knn_gs = GridSearchCV(
        knn_pipe, knn_grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True
    )
    knn_gs.fit(X_train, y_train)

    # Summarize tuning results
    tuning_rows = [
        {
            "Model": "Logistic Regression",
            "Best_CV_Macro_F1": logreg_gs.best_score_,
            "Best_Params": str(logreg_gs.best_params_),
        },
        {
            "Model": "Gaussian Naive Bayes",
            "Best_CV_Macro_F1": nb_gs.best_score_,
            "Best_Params": f"scaler={'QuantileNormal' if isinstance(nb_gs.best_params_['prep'].transformers[0][1].named_steps['scaler'], QuantileTransformer) else 'Standard'}, var_smoothing={nb_gs.best_params_['clf__var_smoothing']}",
        },
        {
            "Model": "k-Nearest Neighbors",
            "Best_CV_Macro_F1": knn_gs.best_score_,
            "Best_Params": str(knn_gs.best_params_),
        },
    ]
    tuning_df = pd.DataFrame(tuning_rows)
    print("\n=== Q2b: 5-FOLD CV TUNING SUMMARY (Scoring = Macro-F1) ===")
    print(tuning_df.to_string(index=False))
    save_table(
        tuning_df,
        TABLES_DIR / "q2_tuning_summary.csv",
        TABLES_DIR / "q2_tuning_summary.tex",
    )

    # Evaluate all 4 models on Validation Set (Test set remains strictly untouched!)
    fitted_models = {
        "Dummy (Majority)": dummy,
        "Logistic Regression": logreg_gs.best_estimator_,
        "Gaussian Naive Bayes": nb_gs.best_estimator_,
        "k-Nearest Neighbors": knn_gs.best_estimator_,
    }

    val_rows = []
    preds_dict = {}
    probs_dict = {}
    for name, mdl in fitted_models.items():
        m, y_pred, y_prob = evaluate_on_validation(name, mdl, X_val, y_val)
        val_rows.append(m)
        preds_dict[name] = y_pred
        probs_dict[name] = y_prob

    val_df_res = pd.DataFrame(val_rows)
    print("\n=== Q2c: VALIDATION PERFORMANCE COMPARISON ===")
    print(val_df_res.to_string(index=False))
    save_table(
        val_df_res,
        TABLES_DIR / "q2_validation_metrics.csv",
        TABLES_DIR / "q2_validation_metrics.tex",
    )

    # Plots
    plot_confusion_matrices(preds_dict, y_val)
    plot_roc_pr_curves(probs_dict, y_val)

    # Save tuned models for Q4 and Q5 reuse
    joblib.dump(logreg_gs.best_estimator_, MODELS_DIR / "q2_logreg.joblib")
    joblib.dump(nb_gs.best_estimator_, MODELS_DIR / "q2_nb.joblib")
    joblib.dump(knn_gs.best_estimator_, MODELS_DIR / "q2_knn.joblib")

    # Q2d: Class imbalance intervention
    best_C = logreg_gs.best_params_["clf__C"]
    run_imbalance_study(X_train, y_train, X_val, y_val, num_cols, cat_cols, best_C)

    # Q2e: Error analysis on the strongest Q2 candidate (by Validation Macro-F1)
    non_dummy = val_df_res[val_df_res["Model"] != "Dummy (Majority)"]
    best_q2_name = non_dummy.sort_values("Macro_F1", ascending=False).iloc[0]["Model"]
    extract_error_analysis(best_q2_name, fitted_models[best_q2_name], X_val, y_val, n_per_type=6)

    print(f"\nQ2 tamamlandı. En iyi Q2 adayı: {best_q2_name}")
    print(f"Grafikler: {FIGURES_DIR} | Tablolar: {TABLES_DIR} | Modeller: {MODELS_DIR}")


if __name__ == "__main__":
    main()
