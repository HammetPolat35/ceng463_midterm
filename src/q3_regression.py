import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from config import (
    RANDOM_SEED, DATA_RAW_DIR, DATA_PROC_DIR, FIGURES_DIR, TABLES_DIR, ROOT_DIR
)
from utils import save_figure, save_table

warnings.filterwarnings("ignore", category=UserWarning)

MODELS_DIR = ROOT_DIR / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================================
# [Q3a] Dataset Audit, Correlation Analysis & Leakage-Safe 60/20/20 Splits
# =========================================================================
def audit_and_split_seoul():
    """Audit Seoul Bike dataset, engineer clean calendar features, and save fixed 60/20/20 splits."""
    df = pd.read_csv(DATA_RAW_DIR / "seoul_bike.csv")
    target_col = "Rented_Bike_Count"

    # Extract clean calendar features from Date (dd/mm/yyyy)
    dt = pd.to_datetime(df["Date"], format="%d/%m/%Y")
    df["Month"] = dt.dt.month
    df["Is_Weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    df_model = df.drop(columns=["Date"]).drop_duplicates().reset_index(drop=True)

    rows = []
    for col in df_model.columns:
        s = df_model[col]
        note = ""
        if col == target_col:
            note = f"Right-skewed target (skew={s.skew():.2f}, zeros={(s == 0).sum()})"
        elif col in ("Temperature_C", "Dew_Point_C"):
            note = "Strongly collinear pair (r ~ 0.91)"
        elif col == "Functioning_Day":
            note = f"Non-functioning days (always 0 rentals): {(s == 'No').sum()} rows"
        elif col in ("Rainfall_mm", "Snowfall_cm"):
            note = f"Zero-inflated ({100.0 * (s == 0).mean():.1f}% zeros)"
        rows.append({
            "Feature": col,
            "Dtype": str(s.dtype),
            "Missing_Count": int(s.isna().sum()),
            "Unique_Values": int(s.nunique()),
            "Mean_or_Mode": round(float(s.mean()), 2) if np.issubdtype(s.dtype, np.number) else str(s.mode().iloc[0]),
            "Audit_Note": note,
        })

    audit_df = pd.DataFrame(rows)
    num_all = df_model.drop(columns=[target_col]).select_dtypes(include=[np.number])
    corr_mat = num_all.corr()
    temp_dew_r = float(corr_mat.loc["Temperature_C", "Dew_Point_C"])

    print("=== Q3a: SEOUL BIKE DATASET AUDIT ===")
    print(f"Shape after dedup: {df_model.shape} | Target Mean: {df_model[target_col].mean():.1f}, "
          f"Std: {df_model[target_col].std():.1f}, Max: {df_model[target_col].max()}")
    print(f"Multicollinearity check -> corr(Temperature_C, Dew_Point_C) = {temp_dew_r:.4f}")
    save_table(
        audit_df,
        TABLES_DIR / "q3a_dataset_audit.csv",
        TABLES_DIR / "q3a_dataset_audit.tex",
    )

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    im = ax.imshow(corr_mat.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_mat.columns)))
    ax.set_yticks(range(len(corr_mat.columns)))
    ax.set_xticklabels(corr_mat.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(corr_mat.columns, fontsize=8.5)
    for i in range(len(corr_mat)):
        for j in range(len(corr_mat)):
            ax.text(j, i, f"{corr_mat.values[i, j]:.2f}", ha="center", va="center", fontsize=7.2)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Q3a: Numeric Predictor Correlation Matrix (Seoul Bike)", fontsize=11, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q3a_correlation_heatmap.png")

    # Fixed 60% Train / 20% Val / 20% Test split (Seed = 51)
    X = df_model.drop(columns=[target_col])
    y = df_model[target_col]

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=RANDOM_SEED
    )

    for name, Xp, yp in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        out = Xp.copy()
        out["target"] = yp.values
        out.to_csv(DATA_PROC_DIR / f"seoul_{name}.csv", index=False)

    print(f"Sabit Splitler Kaydedildi (Seed={RANDOM_SEED}) -> "
          f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)} [KİLİTLİ]")
    return X_train, y_train, X_val, y_val, X_test, y_test


# =========================================================================
# Preprocessing & Metric Helpers
# =========================================================================
def make_reg_preprocessor(num_cols, cat_cols, poly_degree=None):
    """Leakage-safe regression preprocessor with optional polynomial expansion."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
    ])
    ct = ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )
    if poly_degree is not None and poly_degree > 1:
        return Pipeline([
            ("ct", ct),
            ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False)),
            ("poly_scaler", StandardScaler()),
        ])
    return ct


def make_tree_preprocessor(num_cols, cat_cols):
    """Leakage-safe tree preprocessor (imputation + one-hot encoding, no scaling)."""
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def compute_reg_metrics(name, y_true, y_pred):
    """Compute core regression metrics and count physically invalid negative predictions."""
    return {
        "Model": name,
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MedAE": float(median_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Neg_Pred_Count": int(np.sum(y_pred < 0)),
    }


# =========================================================================
# [Q3b & Q3d] Baselines, Regularized Linear Models & Nonlinear Poly-Ridge
# =========================================================================
def train_and_tune_regressors(X_train, y_train, num_cols, cat_cols):
    """Fit baselines and tune Ridge, Lasso, ElasticNet, and Poly-Ridge via 5-Fold CV."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = "neg_root_mean_squared_error"

    dummy = Pipeline([
        ("prep", make_reg_preprocessor(num_cols, cat_cols)),
        ("reg", DummyRegressor(strategy="mean")),
    ]).fit(X_train, y_train)

    ols = Pipeline([
        ("prep", make_reg_preprocessor(num_cols, cat_cols)),
        ("reg", LinearRegression()),
    ]).fit(X_train, y_train)

    ridge_gs = GridSearchCV(
        Pipeline([
            ("prep", make_reg_preprocessor(num_cols, cat_cols)),
            ("reg", Ridge(random_state=RANDOM_SEED)),
        ]),
        {"reg__alpha": np.logspace(-2, 4, 25)},
        cv=cv, scoring=scoring, n_jobs=-1, refit=True,
    ).fit(X_train, y_train)

    lasso_gs = GridSearchCV(
        Pipeline([
            ("prep", make_reg_preprocessor(num_cols, cat_cols)),
            ("reg", Lasso(max_iter=10000, random_state=RANDOM_SEED)),
        ]),
        {"reg__alpha": np.logspace(-2, 2.5, 20)},
        cv=cv, scoring=scoring, n_jobs=-1, refit=True,
    ).fit(X_train, y_train)

    enet_gs = GridSearchCV(
        Pipeline([
            ("prep", make_reg_preprocessor(num_cols, cat_cols)),
            ("reg", ElasticNet(max_iter=10000, random_state=RANDOM_SEED)),
        ]),
        {
            "reg__alpha": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0],
            "reg__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9],
        },
        cv=cv, scoring=scoring, n_jobs=-1, refit=True,
    ).fit(X_train, y_train)

    poly_ridge_gs = GridSearchCV(
        Pipeline([
            ("prep", make_reg_preprocessor(num_cols, cat_cols, poly_degree=2)),
            ("reg", Ridge(random_state=RANDOM_SEED)),
        ]),
        {"reg__alpha": np.logspace(-1, 4, 18)},
        cv=cv, scoring=scoring, n_jobs=-1, refit=True,
    ).fit(X_train, y_train)

    tuning_df = pd.DataFrame([
        {"Model": "Ridge", "Best_CV_RMSE": -ridge_gs.best_score_, "Best_Params": f"alpha={ridge_gs.best_params_['reg__alpha']:.4f}"},
        {"Model": "Lasso", "Best_CV_RMSE": -lasso_gs.best_score_, "Best_Params": f"alpha={lasso_gs.best_params_['reg__alpha']:.4f}"},
        {"Model": "ElasticNet", "Best_CV_RMSE": -enet_gs.best_score_, "Best_Params": str(enet_gs.best_params_)},
        {"Model": "Poly(deg=2) + Ridge", "Best_CV_RMSE": -poly_ridge_gs.best_score_, "Best_Params": f"alpha={poly_ridge_gs.best_params_['reg__alpha']:.4f}"},
    ])
    print("\n=== Q3b/d: 5-FOLD CV REGRESSION TUNING SUMMARY (Scoring = RMSE) ===")
    print(tuning_df.to_string(index=False))
    save_table(
        tuning_df,
        TABLES_DIR / "q3b_tuning_summary.csv",
        TABLES_DIR / "q3b_tuning_summary.tex",
    )

    models = {
        "Dummy (Mean)": dummy,
        "OLS Linear": ols,
        "Ridge": ridge_gs.best_estimator_,
        "Lasso": lasso_gs.best_estimator_,
        "ElasticNet": enet_gs.best_estimator_,
        "Poly(deg=2) + Ridge": poly_ridge_gs.best_estimator_,
    }
    for k, m in models.items():
        safe_k = k.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus").replace("=", "")
        joblib.dump(m, MODELS_DIR / f"q3_{safe_k}.joblib")

    return models


# =========================================================================
# [Q3c] Complexity Curves (Bias–Variance Trade-off: Poly Degree & Tree Depth)
# =========================================================================
def analyze_complexity_curves(X_train, y_train, X_val, y_val, num_cols, cat_cols):
    """Sweep polynomial degree (1-3) and Decision Tree max_depth (1-20) on Train vs Val."""
    rows = []

    # 1. Polynomial degree complexity sweep (degree = 1, 2, 3)
    for deg in [1, 2, 3]:
        prep = make_reg_preprocessor(num_cols, cat_cols, poly_degree=deg if deg > 1 else None)
        X_tr_t = prep.fit_transform(X_train)
        X_va_t = prep.transform(X_val)
        n_feats = X_tr_t.shape[1]

        for alpha, setting in [(0.01, "Weak Ridge (alpha=0.01)"), (3.0, "Tuned Ridge (alpha=3.0)")]:
            mdl = Ridge(alpha=alpha, random_state=RANDOM_SEED).fit(X_tr_t, y_train)
            tr_rmse = float(root_mean_squared_error(y_train, mdl.predict(X_tr_t)))
            va_rmse = float(root_mean_squared_error(y_val, mdl.predict(X_va_t)))
            rows.append({
                "Model_Family": "Polynomial + Ridge",
                "Setting": setting,
                "Complexity_Param": "degree",
                "Param_Value": deg,
                "Num_Features": n_feats,
                "Train_RMSE": tr_rmse,
                "Val_RMSE": va_rmse,
                "Gap_Val_Minus_Train": va_rmse - tr_rmse,
            })

    # 2. Decision Tree max_depth complexity sweep (depth = 1..20)
    tree_prep = make_tree_preprocessor(num_cols, cat_cols)
    X_tr_tree = tree_prep.fit_transform(X_train)
    X_va_tree = tree_prep.transform(X_val)
    n_tree_feats = X_tr_tree.shape[1]

    for d in range(1, 21):
        dt = DecisionTreeRegressor(max_depth=d, random_state=RANDOM_SEED).fit(X_tr_tree, y_train)
        tr_rmse = float(root_mean_squared_error(y_train, dt.predict(X_tr_tree)))
        va_rmse = float(root_mean_squared_error(y_val, dt.predict(X_va_tree)))
        rows.append({
            "Model_Family": "Decision Tree",
            "Setting": "DecisionTreeRegressor",
            "Complexity_Param": "max_depth",
            "Param_Value": d,
            "Num_Features": n_tree_feats,
            "Train_RMSE": tr_rmse,
            "Val_RMSE": va_rmse,
            "Gap_Val_Minus_Train": va_rmse - tr_rmse,
        })

    comp_df = pd.DataFrame(rows)
    poly_df = comp_df[comp_df["Model_Family"] == "Polynomial + Ridge"]
    tree_df = comp_df[comp_df["Model_Family"] == "Decision Tree"]
    best_tree = tree_df.loc[tree_df["Val_RMSE"].idxmin()]

    print("\n=== Q3c: COMPLEXITY CURVES (Polynomial Degree & Decision Tree Depth) ===")
    print(comp_df.to_string(index=False))
    print(f"\nBest Tree Depth on Val: max_depth={int(best_tree['Param_Value'])} "
          f"(Train RMSE={best_tree['Train_RMSE']:.2f}, Val RMSE={best_tree['Val_RMSE']:.2f})")
    save_table(
        comp_df,
        TABLES_DIR / "q3c_complexity_curves.csv",
        TABLES_DIR / "q3c_complexity_curves.tex",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    for setting, style_tr, style_va, color in [
        ("Weak Ridge (alpha=0.01)", "o--", "o-", "#D62728"),
        ("Tuned Ridge (alpha=3.0)", "s--", "s-", "#1F77B4"),
    ]:
        sub = poly_df[poly_df["Setting"] == setting]
        axes[0].plot(sub["Param_Value"], sub["Train_RMSE"], style_tr, color=color, lw=1.8, alpha=0.8,
                     label=f"{setting} — Train")
        axes[0].plot(sub["Param_Value"], sub["Val_RMSE"], style_va, color=color, lw=2.0,
                     label=f"{setting} — Val")

    axes[0].set_xticks([1, 2, 3])
    axes[0].set_xticklabels(["Deg 1\n(16 feats)", "Deg 2\n(152 feats)", "Deg 3\n(968 feats)"])
    axes[0].set_xlabel("Polynomial Degree (Feature Space Complexity)")
    axes[0].set_ylabel("RMSE (bikes/hour)")
    axes[0].set_title("Polynomial + Ridge Complexity Curve", fontsize=10.5, weight="bold")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(tree_df["Param_Value"], tree_df["Train_RMSE"], "o--", color="#1F77B4", lw=1.8,
                 markersize=4, label="Training RMSE")
    axes[1].plot(tree_df["Param_Value"], tree_df["Val_RMSE"], "s-", color="#D62728", lw=2.0,
                 markersize=4, label="Validation RMSE")
    axes[1].axvline(best_tree["Param_Value"], color="#2CA02C", ls=":", lw=1.6,
                    label=f"Min Val RMSE (depth={int(best_tree['Param_Value'])})")
    axes[1].set_xticks(range(1, 21, 2))
    axes[1].set_xlabel("Decision Tree max_depth")
    axes[1].set_ylabel("RMSE (bikes/hour)")
    axes[1].set_title("Decision Tree Depth Complexity Curve", fontsize=10.5, weight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    fig.suptitle("Q3c: Training vs Validation Complexity Curves (Bias–Variance Trade-off)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q3c_complexity_curves.png")
    return comp_df


# =========================================================================
# [Q3d] Regularization Paths, Shrinkage vs Sparsity & Multicollinearity
# =========================================================================
def analyze_regularization_and_coefs(models, X_train, y_train, X_val, y_val, num_cols, cat_cols):
    """Plot Ridge vs Lasso regularization paths and inspect standardized coefficients."""
    prep = make_reg_preprocessor(num_cols, cat_cols)
    X_tr_t = prep.fit_transform(X_train)
    X_va_t = prep.transform(X_val)
    ohe_names = prep.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols)
    feat_names = list(num_cols) + list(ohe_names)

    coef_df = pd.DataFrame({
        "Feature": feat_names,
        "OLS": models["OLS Linear"].named_steps["reg"].coef_,
        "Ridge": models["Ridge"].named_steps["reg"].coef_,
        "Lasso": models["Lasso"].named_steps["reg"].coef_,
        "ElasticNet": models["ElasticNet"].named_steps["reg"].coef_,
    })
    coef_df["Abs_OLS"] = coef_df["OLS"].abs()
    coef_df = coef_df.sort_values("Abs_OLS", ascending=False).drop(columns=["Abs_OLS"]).reset_index(drop=True)
    print("\n=== Q3d: STANDARDIZED LINEAR COEFFICIENTS (OLS vs Ridge vs Lasso vs ElasticNet) ===")
    print(coef_df.to_string(index=False))
    save_table(
        coef_df,
        TABLES_DIR / "q3d_linear_coefficients.csv",
        TABLES_DIR / "q3d_linear_coefficients.tex",
    )

    alphas_r = np.logspace(-1, 5, 35)
    alphas_l = np.logspace(-1, 3, 35)
    key_feats = ["Temperature_C", "Dew_Point_C", "Humidity_Pct", "Hour", "Solar_Radiation", "Functioning_Day_Yes"]
    key_idx = [feat_names.index(f) for f in key_feats if f in feat_names]
    key_labels = [feat_names[i] for i in key_idx]

    r_coefs, r_val_rmse = [], []
    for a in alphas_r:
        m = Ridge(alpha=a, random_state=RANDOM_SEED).fit(X_tr_t, y_train)
        r_coefs.append(m.coef_[key_idx])
        r_val_rmse.append(root_mean_squared_error(y_val, m.predict(X_va_t)))

    l_coefs, l_val_rmse, l_nonzero = [], [], []
    for a in alphas_l:
        m = Lasso(alpha=a, max_iter=10000, random_state=RANDOM_SEED).fit(X_tr_t, y_train)
        l_coefs.append(m.coef_[key_idx])
        l_val_rmse.append(root_mean_squared_error(y_val, m.predict(X_va_t)))
        l_nonzero.append(int(np.sum(np.abs(m.coef_) > 1e-6)))

    r_coefs = np.array(r_coefs)
    l_coefs = np.array(l_coefs)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    for i, lbl in enumerate(key_labels):
        axes[0].plot(alphas_r, r_coefs[:, i], lw=1.8, label=lbl)
        axes[1].plot(alphas_l, l_coefs[:, i], lw=1.8, label=lbl)

    axes[0].set_xscale("log")
    axes[0].axhline(0, color="k", lw=0.7, ls="--")
    axes[0].set_xlabel("alpha (log scale)")
    axes[0].set_ylabel("Standardized Coefficient")
    axes[0].set_title("Ridge Path (Smooth Shrinkage)", fontsize=10, weight="bold")
    axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3)

    axes[1].set_xscale("log")
    axes[1].axhline(0, color="k", lw=0.7, ls="--")
    axes[1].set_xlabel("alpha (log scale)")
    axes[1].set_title("Lasso Path (Feature Sparsity)", fontsize=10, weight="bold")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)

    ax2_twin = axes[2].twinx()
    l1 = axes[2].plot(alphas_l, l_val_rmse, "o-", color="#D62728", lw=1.8, markersize=3.5, label="Lasso Val RMSE")
    l2 = ax2_twin.plot(alphas_l, l_nonzero, "s--", color="#1F77B4", lw=1.8, markersize=3.5, label="Non-zero Features")
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Lasso alpha (log scale)")
    axes[2].set_ylabel("Validation RMSE", color="#D62728")
    ax2_twin.set_ylabel(f"Active Features (out of {len(feat_names)})", color="#1F77B4")
    axes[2].set_title("Lasso Sparsity vs Val RMSE", fontsize=10, weight="bold")
    lines = l1 + l2
    axes[2].legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.suptitle("Q3d: Regularization Paths & Multicollinearity Behavior (Seoul Bike)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q3d_regularization_paths.png")
    return coef_df


# =========================================================================
# [Q3e] Metrics, Residual Diagnostics, Error Cases & Final Test Evaluation
# =========================================================================
def evaluate_residuals_and_test(models, X_train, y_train, X_val, y_val, X_test, y_test, num_cols, cat_cols):
    """Evaluate all candidates (incl. log1p target transform), plot residuals, inspect worst errors, and run one-time test eval."""
    best_poly_alpha = models["Poly(deg=2) + Ridge"].named_steps["reg"].alpha
    best_ridge_alpha = models["Ridge"].named_steps["reg"].alpha

    log_ridge = TransformedTargetRegressor(
        regressor=Pipeline([
            ("prep", make_reg_preprocessor(num_cols, cat_cols)),
            ("reg", Ridge(alpha=best_ridge_alpha, random_state=RANDOM_SEED)),
        ]),
        func=np.log1p,
        inverse_func=np.expm1,
    ).fit(X_train, y_train)

    log_poly_ridge = TransformedTargetRegressor(
        regressor=Pipeline([
            ("prep", make_reg_preprocessor(num_cols, cat_cols, poly_degree=2)),
            ("reg", Ridge(alpha=best_poly_alpha, random_state=RANDOM_SEED)),
        ]),
        func=np.log1p,
        inverse_func=np.expm1,
    ).fit(X_train, y_train)

    all_val_candidates = {
        **models,
        "Ridge (log1p)": log_ridge,
        "Poly(deg=2) + Ridge (log1p)": log_poly_ridge,
    }

    # 1. Unified validation metrics table (all 6 raw-target models + 2 log1p variants)
    val_rows = []
    preds = {}
    for name, mdl in all_val_candidates.items():
        yp = mdl.predict(X_val)
        preds[name] = yp
        val_rows.append(compute_reg_metrics(name, y_val, yp))

    val_df = pd.DataFrame(val_rows).sort_values("RMSE").reset_index(drop=True)
    print("\n=== Q3e-1: VALIDATION PERFORMANCE COMPARISON (All Candidates + log1p) ===")
    print(val_df.to_string(index=False))
    save_table(
        val_df,
        TABLES_DIR / "q3e_validation_metrics.csv",
        TABLES_DIR / "q3e_validation_metrics.tex",
    )

    # 2. Residual diagnostics comparing Ridge (linear) vs Poly(deg=2) + Ridge (nonlinear)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    for row_idx, mname in enumerate(["Ridge", "Poly(deg=2) + Ridge"]):
        yp = preds[mname]
        resid = y_val.values - yp

        axes[row_idx, 0].scatter(y_val, yp, alpha=0.25, s=12, color="#4C78A8")
        lims = [min(y_val.min(), yp.min()), max(y_val.max(), yp.max())]
        axes[row_idx, 0].plot(lims, lims, "r--", lw=1.5)
        axes[row_idx, 0].set_xlabel("Actual Rented Bikes")
        axes[row_idx, 0].set_ylabel("Predicted Rented Bikes")
        axes[row_idx, 0].set_title(f"{mname}: Actual vs Predicted", fontsize=9.8, weight="bold")
        axes[row_idx, 0].grid(alpha=0.3)

        axes[row_idx, 1].scatter(yp, resid, alpha=0.25, s=12, color="#F58518")
        axes[row_idx, 1].axhline(0, color="r", ls="--", lw=1.4)
        axes[row_idx, 1].set_xlabel("Predicted Rented Bikes")
        axes[row_idx, 1].set_ylabel("Residual (Actual - Pred)")
        axes[row_idx, 1].set_title(f"{mname}: Residuals vs Predicted", fontsize=9.8, weight="bold")
        axes[row_idx, 1].grid(alpha=0.3)

        (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
        axes[row_idx, 2].scatter(osm, osr, alpha=0.35, s=10, color="#54A24B")
        axes[row_idx, 2].plot(osm, slope * osm + intercept, "r--", lw=1.4)
        axes[row_idx, 2].set_xlabel("Theoretical Quantiles")
        axes[row_idx, 2].set_ylabel("Ordered Residuals")
        axes[row_idx, 2].set_title(f"{mname}: Residual Q-Q Plot", fontsize=9.8, weight="bold")
        axes[row_idx, 2].grid(alpha=0.3)

    fig.suptitle("Q3e: Residual Diagnostics — Linear Ridge vs Polynomial(deg=2) Ridge (Validation)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q3e_residual_diagnostics.png")

    # 3. Select winner strictly from Validation RMSE & inspect 10 largest validation errors
    best_name = min(
        all_val_candidates.keys(),
        key=lambda k: root_mean_squared_error(y_val, preds[k]),
    )
    best_model = all_val_candidates[best_name]

    val_pred = preds[best_name]
    err_df = X_val.copy().reset_index(drop=True)
    err_df["actual"] = y_val.values
    err_df["predicted"] = np.round(val_pred, 1)
    err_df["residual"] = np.round(y_val.values - val_pred, 1)
    err_df["abs_error"] = np.abs(err_df["residual"])

    under = err_df.sort_values("residual", ascending=False).head(5).copy()
    under["error_dir"] = "Under-Prediction"
    over = err_df.sort_values("residual", ascending=True).head(5).copy()
    over["error_dir"] = "Over-Prediction"
    worst10 = pd.concat([under, over], ignore_index=True)

    print(f"\n=== Q3e-2: TOP 10 WORST VALIDATION ERRORS ({best_name}) ===")
    cols_show = [
        "error_dir", "actual", "predicted", "residual",
        "Hour", "Temperature_C", "Humidity_Pct", "Rainfall_mm", "Seasons", "Holiday", "Functioning_Day",
    ]
    print(worst10[cols_show].to_string(index=False))
    save_table(
        worst10,
        TABLES_DIR / "q3e_worst_val_errors.csv",
        TABLES_DIR / "q3e_worst_val_errors.tex",
    )

    # 4. ONE-TIME FINAL EVALUATION ON LOCKED seoul_test.csv
    print("\n" + "=" * 72)
    print("UNLOCKING seoul_test.csv FOR ONE-TIME FINAL REGRESSION EVALUATION")
    print("=" * 72)

    test_roster = [
        "Dummy (Mean)",
        "OLS Linear",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "Poly(deg=2) + Ridge",
        "Poly(deg=2) + Ridge (log1p)",
    ]
    test_rows = []
    for mname in test_roster:
        mdl = all_val_candidates[mname]
        val_rmse = float(root_mean_squared_error(y_val, preds[mname]))
        t_pred = mdl.predict(X_test)
        m = compute_reg_metrics(
            f"SELECTED: {mname}" if mname == best_name else mname,
            y_test,
            t_pred,
        )
        m["Val_RMSE"] = val_rmse
        m["Test_Minus_Val_RMSE"] = m["RMSE"] - val_rmse
        test_rows.append(m)

    test_df = pd.DataFrame(test_rows)[[
        "Model", "Val_RMSE", "RMSE", "Test_Minus_Val_RMSE", "MAE", "MedAE", "R2", "Neg_Pred_Count"
    ]]
    print(f"\n=== Q3e-3: FINAL TEST SET RESULTS (seoul_test.csv, N={len(y_test)}) ===")
    print(test_df.to_string(index=False))
    save_table(
        test_df,
        TABLES_DIR / "q3e_final_test_results.csv",
        TABLES_DIR / "q3e_final_test_results.tex",
    )
    joblib.dump(best_model, MODELS_DIR / "q3_final_winner.joblib")
    print(f"\nQ3 tamamlandı. En iyi regresyon modeli: {best_name}")


def main():
    X_train, y_train, X_val, y_val, X_test, y_test = audit_and_split_seoul()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    # Q3b: Baselines & regularized regression tuning
    models = train_and_tune_regressors(X_train, y_train, num_cols, cat_cols)

    # Q3c: Training vs Validation complexity curves (bias-variance trade-off)
    analyze_complexity_curves(X_train, y_train, X_val, y_val, num_cols, cat_cols)

    # Q3d: Regularization paths, shrinkage vs sparsity & multicollinearity
    analyze_regularization_and_coefs(models, X_train, y_train, X_val, y_val, num_cols, cat_cols)

    # Q3e: Metrics, residual diagnostics, error cases & one-time test evaluation
    evaluate_residuals_and_test(
        models, X_train, y_train, X_val, y_val, X_test, y_test, num_cols, cat_cols
    )


if __name__ == "__main__":
    main()