#Bu kod AdaBoost ve HistGradientBoosting'in overfit olmasını incelemek için oluşturuldu.
#Bu kodu çalıştırıp q4a_tuning_summary.csv'yi inceleyebilirsiniz.


import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

from config import (
    RANDOM_SEED, DATA_PROC_DIR, FIGURES_DIR, TABLES_DIR, ROOT_DIR
)
from utils import save_figure, save_table

warnings.filterwarnings("ignore", category=FutureWarning)

MODELS_DIR = ROOT_DIR / "outputs" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================================
# Helper: Leakage-Safe Preprocessor
# =========================================================================
def make_tree_preprocessor(num_cols, cat_cols):
    """Leakage-safe tree preprocessor (no numeric scaling required for trees)."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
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


# =========================================================================
# [Q4a] Consistent 5-Fold Stratified CV Tuning (DT, RF, AdaBoost, HGB)
# =========================================================================
def tune_tree_and_ensembles(X_train, y_train, X_val, y_val, num_cols, cat_cols):
    """5-Fold Stratified CV tuning for Decision Tree, Random Forest, AdaBoost, and HistGradientBoosting."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 1. Decision Tree (Gini default; compared against entropy/log_loss in Q4b)
    dt_gs = GridSearchCV(
        Pipeline([
            ("prep", make_tree_preprocessor(num_cols, cat_cols)),
            ("clf", DecisionTreeClassifier(random_state=RANDOM_SEED)),
        ]),
        {
            "clf__max_depth": [3, 5, 7, 10, None],
            "clf__min_samples_leaf": [5, 15, 30],
            "clf__ccp_alpha": [0.0, 0.002, 0.005],
            "clf__class_weight": [None, "balanced"],
        },
        cv=cv, scoring="f1_macro", n_jobs=-1, refit=True,
    )
    dt_gs.fit(X_train, y_train)

    # 2. Random Forest (bagging + feature subsampling)
    rf_gs = GridSearchCV(
        Pipeline([
            ("prep", make_tree_preprocessor(num_cols, cat_cols)),
            ("clf", RandomForestClassifier(
                n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1
            )),
        ]),
        {
            "clf__max_depth": [6, 10, 16, None],
            "clf__min_samples_leaf": [2, 5, 15],
            "clf__max_features": ["sqrt", 0.5],
            "clf__class_weight": [None, "balanced", "balanced_subsample"],
        },
        cv=cv, scoring="f1_macro", n_jobs=-1, refit=True,
    )
    rf_gs.fit(X_train, y_train)

    # 3. AdaBoost (sequential sample-reweighting boosting)
    ada_gs = GridSearchCV(
        Pipeline([
            ("prep", make_tree_preprocessor(num_cols, cat_cols)),
            ("clf", AdaBoostClassifier(
                estimator=DecisionTreeClassifier(random_state=RANDOM_SEED),
                random_state=RANDOM_SEED,
            )),
        ]),
        {
            "clf__estimator__max_depth": [1, 2, 3],
            "clf__estimator__class_weight": [None, "balanced"],
            "clf__n_estimators": [50, 100, 200],
            "clf__learning_rate": [0.05, 0.2, 0.5, 1.0],
        },
        cv=cv, scoring="f1_macro", n_jobs=-1, refit=True,
    )
    ada_gs.fit(X_train, y_train)

    # 4. HistGradientBoosting (gradient boosting in scikit-learn)
    hgb_gs = GridSearchCV(
        Pipeline([
            ("prep", make_tree_preprocessor(num_cols, cat_cols)),
            ("clf", HistGradientBoostingClassifier(random_state=RANDOM_SEED)),
        ]),
        {
            "clf__learning_rate": [0.03, 0.08, 0.15],
            "clf__max_iter": [100, 200],
            "clf__max_leaf_nodes": [15, 31],
            "clf__min_samples_leaf": [20, 50],
            "clf__class_weight": [None, "balanced"],
        },
        cv=cv, scoring="f1_macro", n_jobs=-1, refit=True,
    )
    hgb_gs.fit(X_train, y_train)

    # Compare refitted training performance with cross-validation and held-out validation.
    tuning_df = pd.DataFrame([
        {
            "Model": name,
            "Train_Macro_F1": f1_score(y_train, gs.best_estimator_.predict(X_train), average="macro"),
            "Best_CV_Macro_F1": gs.best_score_,
            "Val_Macro_F1": f1_score(y_val, gs.best_estimator_.predict(X_val), average="macro"),
            "Best_Params": str(gs.best_params_),
        }
        for name, gs in [
            ("Decision Tree", dt_gs),
            ("Random Forest", rf_gs),
            ("AdaBoost", ada_gs),
            ("HistGradientBoosting", hgb_gs),
        ]
    ])
    tuning_df["Train_CV_Gap"] = tuning_df["Train_Macro_F1"] - tuning_df["Best_CV_Macro_F1"]
    tuning_df["Train_Val_Gap"] = tuning_df["Train_Macro_F1"] - tuning_df["Val_Macro_F1"]

    print("\n=== Q4a: 5-FOLD STRATIFIED CV TUNING SUMMARY (Scoring = Macro-F1) ===")
    print(tuning_df.to_string(index=False))
    save_table(
        tuning_df,
        TABLES_DIR / "q4a_tuning_summary.csv",
        TABLES_DIR / "q4a_tuning_summary.tex",
    )

    # Save tuned Q4 models (keeping exact filenames for Q5 compatibility)
    joblib.dump(dt_gs.best_estimator_, MODELS_DIR / "q4_dt.joblib")
    joblib.dump(rf_gs.best_estimator_, MODELS_DIR / "q4_rf.joblib")
    joblib.dump(ada_gs.best_estimator_, MODELS_DIR / "q4_adaboost.joblib")
    joblib.dump(hgb_gs.best_estimator_, MODELS_DIR / "q4_hgb.joblib")

    q4_models = {
        "Decision Tree": dt_gs.best_estimator_,
        "Random Forest": rf_gs.best_estimator_,
        "AdaBoost": ada_gs.best_estimator_,
        "HistGradientBoosting": hgb_gs.best_estimator_,
    }
    return q4_models, dt_gs


# =========================================================================
# [Q4b] Single Decision Tree: Criterion Study & Top-3 Tree Visualization
# =========================================================================
def run_dt_criterion_study(dt_gini_gs, X_train, y_train, X_val, y_val, num_cols, cat_cols):
    """Compare Gini impurity vs Entropy vs Log Loss under identical 5-fold CV grid."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows = []

    for crit in ["gini", "entropy", "log_loss"]:
        if crit == "gini":
            gs = dt_gini_gs
        else:
            gs = GridSearchCV(
                Pipeline([
                    ("prep", make_tree_preprocessor(num_cols, cat_cols)),
                    ("clf", DecisionTreeClassifier(criterion=crit, random_state=RANDOM_SEED)),
                ]),
                {
                    "clf__max_depth": [3, 5, 7, 10, None],
                    "clf__min_samples_leaf": [5, 15, 30],
                    "clf__ccp_alpha": [0.0, 0.002, 0.005],
                    "clf__class_weight": [None, "balanced"],
                },
                cv=cv, scoring="f1_macro", n_jobs=-1, refit=True,
            )
            gs.fit(X_train, y_train)

        best = gs.best_estimator_
        tr_f1 = f1_score(y_train, best.predict(X_train), average="macro")
        va_f1 = f1_score(y_val, best.predict(X_val), average="macro")
        va_acc = accuracy_score(y_val, best.predict(X_val))
        va_auc = roc_auc_score(y_val, best.predict_proba(X_val)[:, 1])
        clf = best.named_steps["clf"]
        rows.append({
            "Criterion": crit,
            "Best_CV_Macro_F1": gs.best_score_,
            "Train_Macro_F1": tr_f1,
            "Val_Macro_F1": va_f1,
            "Val_Accuracy": va_acc,
            "Val_ROC_AUC": va_auc,
            "Actual_Depth": clf.get_depth(),
            "Num_Leaves": clf.get_n_leaves(),
            "Best_Params": str(gs.best_params_),
        })

    crit_df = pd.DataFrame(rows)
    print("\n=== Q4b: DECISION TREE CRITERION COMPARISON (Gini vs Entropy vs Log Loss) ===")
    print(crit_df.to_string(index=False))
    save_table(
        crit_df,
        TABLES_DIR / "q4b_dt_criterion_comparison.csv",
        TABLES_DIR / "q4b_dt_criterion_comparison.tex",
    )
    return crit_df


def plot_interpretable_tree(dt_pipe, num_cols, cat_cols):
    """Visualize the top 3 levels of the tuned Decision Tree for rule interpretability."""
    prep = dt_pipe.named_steps["prep"]
    clf = dt_pipe.named_steps["clf"]
    ohe_names = prep.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols)
    feature_names = list(num_cols) + list(ohe_names)

    fig, ax = plt.subplots(figsize=(16, 7.5))
    plot_tree(
        clf,
        max_depth=3,
        feature_names=feature_names,
        class_names=["no", "yes"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Q4b: Tuned Decision Tree (Top 3 Levels for Interpretability)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q4b_decision_tree_top3.png")


# =========================================================================
# [Q4c] Random Forest Study: n_estimators, max_depth, max_features
# =========================================================================
def run_rf_study(rf_pipe, X_train, y_train, X_val, y_val, num_cols, cat_cols):
    """Study Random Forest sensitivity to n_estimators, max_depth, and max_features."""
    prep = make_tree_preprocessor(num_cols, cat_cols)
    X_tr = prep.fit_transform(X_train)
    X_va = prep.transform(X_val)

    base = rf_pipe.named_steps["clf"].get_params()
    base_depth = base["max_depth"]
    base_leaf = base["min_samples_leaf"]
    base_feat = base["max_features"]
    base_cw = base["class_weight"]

    rows = []

    for n in [10, 25, 50, 100, 200, 300, 500]:
        mdl = RandomForestClassifier(
            n_estimators=n, max_depth=base_depth, min_samples_leaf=base_leaf,
            max_features=base_feat, class_weight=base_cw,
            random_state=RANDOM_SEED, n_jobs=-1,
        ).fit(X_tr, y_train)
        rows.append({
            "Sweep": "n_estimators",
            "Param_Value": str(n),
            "Train_Macro_F1": f1_score(y_train, mdl.predict(X_tr), average="macro"),
            "Val_Macro_F1": f1_score(y_val, mdl.predict(X_va), average="macro"),
            "Val_ROC_AUC": roc_auc_score(y_val, mdl.predict_proba(X_va)[:, 1]),
        })

    for d in [2, 4, 6, 8, 10, 14, 20, None]:
        mdl = RandomForestClassifier(
            n_estimators=300, max_depth=d, min_samples_leaf=base_leaf,
            max_features=base_feat, class_weight=base_cw,
            random_state=RANDOM_SEED, n_jobs=-1,
        ).fit(X_tr, y_train)
        rows.append({
            "Sweep": "max_depth",
            "Param_Value": "None" if d is None else str(d),
            "Train_Macro_F1": f1_score(y_train, mdl.predict(X_tr), average="macro"),
            "Val_Macro_F1": f1_score(y_val, mdl.predict(X_va), average="macro"),
            "Val_ROC_AUC": roc_auc_score(y_val, mdl.predict_proba(X_va)[:, 1]),
        })

    for mf in ["sqrt", "log2", 0.3, 0.5, 0.8, 1.0]:
        mdl = RandomForestClassifier(
            n_estimators=300, max_depth=base_depth, min_samples_leaf=base_leaf,
            max_features=mf, class_weight=base_cw,
            random_state=RANDOM_SEED, n_jobs=-1,
        ).fit(X_tr, y_train)
        rows.append({
            "Sweep": "max_features",
            "Param_Value": str(mf),
            "Train_Macro_F1": f1_score(y_train, mdl.predict(X_tr), average="macro"),
            "Val_Macro_F1": f1_score(y_val, mdl.predict(X_va), average="macro"),
            "Val_ROC_AUC": roc_auc_score(y_val, mdl.predict_proba(X_va)[:, 1]),
        })

    rf_df = pd.DataFrame(rows)
    rf_df["Gen_Gap"] = rf_df["Train_Macro_F1"] - rf_df["Val_Macro_F1"]
    print("\n=== Q4c: RANDOM FOREST PARAMETER STUDY (Train vs Val Macro-F1) ===")
    print(rf_df.to_string(index=False))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    for ax, (sw, title) in zip(axes, [
        ("n_estimators", "RF: Number of Trees (n_estimators)"),
        ("max_depth", "RF: Maximum Depth (max_depth)"),
        ("max_features", "RF: Feature Subsampling (max_features)"),
    ]):
        sub = rf_df[rf_df["Sweep"] == sw]
        x = np.arange(len(sub))
        ax.plot(x, sub["Train_Macro_F1"], "o--", lw=1.8, label="Train Macro-F1")
        ax.plot(x, sub["Val_Macro_F1"], "s-", lw=2.0, label="Val Macro-F1")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["Param_Value"])
        ax.set_xlabel(sw)
        ax.set_ylabel("Macro-F1")
        ax.set_title(title, fontsize=10, weight="bold")
        ax.legend(fontsize=8.5)
        ax.grid(alpha=0.3)

    fig.suptitle("Q4c: Random Forest Complexity Study (Train vs Validation)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q4c_rf_complexity_curves.png")
    return rf_df


# =========================================================================
# [Q4d] Boosting Complexity Study: n_estimators / max_iter x learning_rate
# =========================================================================
def run_boosting_study(ada_pipe, hgb_pipe, X_train, y_train, X_val, y_val, num_cols, cat_cols):
    """Examine estimators vs learning rate for AdaBoost and HistGradientBoosting."""
    prep = make_tree_preprocessor(num_cols, cat_cols)
    X_tr = prep.fit_transform(X_train)
    X_va = prep.transform(X_val)

    ada_est = ada_pipe.named_steps["clf"].estimator
    ada_depth = ada_est.max_depth
    ada_cw = ada_est.class_weight

    hgb_params = hgb_pipe.named_steps["clf"].get_params()
    hgb_leaves = hgb_params["max_leaf_nodes"]
    hgb_leaf = hgb_params["min_samples_leaf"]
    hgb_cw = hgb_params["class_weight"]

    rows = []
    n_grid = [20, 50, 100, 200, 300]

    for lr in [0.05, 0.2, 0.5, 1.0]:
        for n in n_grid:
            mdl = AdaBoostClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=ada_depth, class_weight=ada_cw, random_state=RANDOM_SEED
                ),
                n_estimators=n, learning_rate=lr, random_state=RANDOM_SEED,
            ).fit(X_tr, y_train)
            rows.append({
                "Model": "AdaBoost",
                "Learning_Rate": lr,
                "N_Estimators": n,
                "Train_Macro_F1": f1_score(y_train, mdl.predict(X_tr), average="macro"),
                "Val_Macro_F1": f1_score(y_val, mdl.predict(X_va), average="macro"),
                "Val_ROC_AUC": roc_auc_score(y_val, mdl.predict_proba(X_va)[:, 1]),
            })

    for lr in [0.03, 0.08, 0.15, 0.30]:
        for n in n_grid:
            mdl = HistGradientBoostingClassifier(
                max_iter=n, learning_rate=lr, max_leaf_nodes=hgb_leaves,
                min_samples_leaf=hgb_leaf, class_weight=hgb_cw,
                random_state=RANDOM_SEED,
            ).fit(X_tr, y_train)
            rows.append({
                "Model": "HistGradientBoosting",
                "Learning_Rate": lr,
                "N_Estimators": n,
                "Train_Macro_F1": f1_score(y_train, mdl.predict(X_tr), average="macro"),
                "Val_Macro_F1": f1_score(y_val, mdl.predict(X_va), average="macro"),
                "Val_ROC_AUC": roc_auc_score(y_val, mdl.predict_proba(X_va)[:, 1]),
            })

    boost_df = pd.DataFrame(rows)
    boost_df["Gen_Gap"] = boost_df["Train_Macro_F1"] - boost_df["Val_Macro_F1"]
    print("\n=== Q4d: BOOSTING COMPLEXITY STUDY (N_Estimators x Learning Rate) ===")
    print(boost_df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    colors = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728"]

    for ax, (mname, lrs, xlabel) in zip(axes, [
        ("AdaBoost", [0.05, 0.2, 0.5, 1.0], "AdaBoost n_estimators"),
        ("HistGradientBoosting", [0.03, 0.08, 0.15, 0.30], "HistGradientBoosting max_iter"),
    ]):
        sub_m = boost_df[boost_df["Model"] == mname]
        for lr, col in zip(lrs, colors):
            s = sub_m[sub_m["Learning_Rate"] == lr]
            ax.plot(s["N_Estimators"], s["Train_Macro_F1"], "o--", color=col, lw=1.3, alpha=0.55)
            ax.plot(s["N_Estimators"], s["Val_Macro_F1"], "s-", color=col, lw=2.0, label=f"lr={lr} (Val; dashed=Train)")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"{mname}: Learning Rate vs Estimators", fontsize=10.5, weight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    fig.suptitle("Q4d: Boosting Complexity Curves (Solid = Validation, Dashed = Training)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q4d_boosting_complexity_curves.png")
    return boost_df


# =========================================================================
# [Q4e] Unified Comparison (Metrics, Timing) & Feature Importance
# =========================================================================
def evaluate_and_compare_models(q4_models, X_train, y_train, X_val, y_val):
    """Compare all Q4 tree/ensemble models with saved Q2 models on the same validation set."""
    all_models = {}

    q2_files = [
        ("Q2: Logistic Regression", MODELS_DIR / "q2_logreg.joblib"),
        ("Q2: Gaussian Naive Bayes", MODELS_DIR / "q2_nb.joblib"),
        ("Q2: k-Nearest Neighbors", MODELS_DIR / "q2_knn.joblib"),
    ]
    for name, path in q2_files:
        if path.exists():
            all_models[name] = joblib.load(path)

    for name, mdl in q4_models.items():
        all_models[f"Q4: {name}"] = mdl

    rows = []
    for name, mdl in all_models.items():
        fresh = clone(mdl)
        t0 = time.perf_counter()
        fresh.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        y_pred = fresh.predict(X_val)
        y_prob = fresh.predict_proba(X_val)[:, 1]
        infer_ms = (time.perf_counter() - t1) * 1000.0

        rep = classification_report(
            y_val, y_pred, target_names=["no", "yes"], output_dict=True, zero_division=0
        )
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_val, y_pred),
            "Macro_F1": f1_score(y_val, y_pred, average="macro"),
            "ROC_AUC": roc_auc_score(y_val, y_prob),
            "PR_AUC": average_precision_score(y_val, y_prob),
            "Prec_yes": rep["yes"]["precision"],
            "Rec_yes": rep["yes"]["recall"],
            "F1_yes": rep["yes"]["f1-score"],
            "Fit_Sec": round(fit_sec, 4),
            "Infer_ms": round(infer_ms, 2),
        })

    comp_df = pd.DataFrame(rows).sort_values("Macro_F1", ascending=False).reset_index(drop=True)
    print("\n=== Q4e-1: VALIDATION COMPARISON (Q4 Trees/Ensembles vs Q2 References) ===")
    print(comp_df.to_string(index=False))
    save_table(
        comp_df,
        TABLES_DIR / "q4e_validation_comparison.csv",
        TABLES_DIR / "q4e_validation_comparison.tex",
    )
    return comp_df


def analyze_feature_importance(rf_pipe, hgb_pipe, X_val, y_val, num_cols, cat_cols):
    """Compare RF Impurity (MDI) importance aggregated per original feature vs Validation Permutation Importance."""
    rf_prep = rf_pipe.named_steps["prep"]
    rf_clf = rf_pipe.named_steps["clf"]
    raw_mdi = rf_clf.feature_importances_
    ohe = rf_prep.named_transformers_["cat"].named_steps["onehot"]

    mdi_by_feat = {}
    idx = 0
    for col in num_cols:
        mdi_by_feat[col] = float(raw_mdi[idx])
        idx += 1
    for col, cats in zip(cat_cols, ohe.categories_):
        n_cats = len(cats)
        mdi_by_feat[col] = float(np.sum(raw_mdi[idx : idx + n_cats]))
        idx += n_cats

    perm_rf = permutation_importance(
        rf_pipe, X_val, y_val, scoring="f1_macro", n_repeats=15,
        random_state=RANDOM_SEED, n_jobs=-1,
    )
    perm_hgb = permutation_importance(
        hgb_pipe, X_val, y_val, scoring="f1_macro", n_repeats=15,
        random_state=RANDOM_SEED, n_jobs=-1,
    )

    feat_names = list(X_val.columns)
    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "RF_MDI_Agg": [mdi_by_feat[f] for f in feat_names],
        "RF_Perm_Mean": perm_rf.importances_mean,
        "RF_Perm_Std": perm_rf.importances_std,
        "HGB_Perm_Mean": perm_hgb.importances_mean,
        "HGB_Perm_Std": perm_hgb.importances_std,
    }).sort_values("RF_Perm_Mean", ascending=False).reset_index(drop=True)

    print("\n=== Q4e-2: FEATURE IMPORTANCE (RF MDI vs Validation Permutation Importance) ===")
    print(imp_df.to_string(index=False))

    top_n = 10
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))

    d_mdi = imp_df.sort_values("RF_MDI_Agg", ascending=True).tail(top_n)
    axes[0].barh(d_mdi["Feature"], d_mdi["RF_MDI_Agg"], color="#4C78A8")
    axes[0].set_title("RF Impurity (MDI, Aggregated)", fontsize=10, weight="bold")
    axes[0].set_xlabel("Mean Decrease in Impurity")
    axes[0].grid(axis="x", alpha=0.3)

    d_rfp = imp_df.sort_values("RF_Perm_Mean", ascending=True).tail(top_n)
    axes[1].barh(d_rfp["Feature"], d_rfp["RF_Perm_Mean"], xerr=d_rfp["RF_Perm_Std"], color="#F58518")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_title("RF Permutation Importance (Val)", fontsize=10, weight="bold")
    axes[1].set_xlabel("Macro-F1 Drop")
    axes[1].grid(axis="x", alpha=0.3)

    d_hgbp = imp_df.sort_values("HGB_Perm_Mean", ascending=True).tail(top_n)
    axes[2].barh(d_hgbp["Feature"], d_hgbp["HGB_Perm_Mean"], xerr=d_hgbp["HGB_Perm_Std"], color="#54A24B")
    axes[2].axvline(0, color="k", lw=0.8)
    axes[2].set_title("HGB Permutation Importance (Val)", fontsize=10, weight="bold")
    axes[2].set_xlabel("Macro-F1 Drop")
    axes[2].grid(axis="x", alpha=0.3)

    fig.suptitle("Q4e: Feature Importance Comparison (Top 10 Features)", fontsize=12, weight="bold")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "q4e_feature_importance.png")
    return imp_df


def main():
    train_df = pd.read_csv(DATA_PROC_DIR / "bank_train.csv")
    val_df = pd.read_csv(DATA_PROC_DIR / "bank_val.csv")

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_val, y_val = val_df.drop(columns=["target"]), val_df["target"]

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    # Q4a: Tune Decision Tree, Random Forest, AdaBoost, and HistGradientBoosting
    q4_models, dt_gs = tune_tree_and_ensembles(X_train, y_train, X_val, y_val, num_cols, cat_cols)

    # Q4b: Criterion comparison and top-3 tree visualization
    run_dt_criterion_study(dt_gs, X_train, y_train, X_val, y_val, num_cols, cat_cols)
    plot_interpretable_tree(q4_models["Decision Tree"], num_cols, cat_cols)

    # Q4c: Random Forest complexity study (n_estimators, max_depth, max_features)
    run_rf_study(q4_models["Random Forest"], X_train, y_train, X_val, y_val, num_cols, cat_cols)

    # Q4d: Boosting complexity study (AdaBoost & HGB: estimators x learning rate)
    run_boosting_study(
        q4_models["AdaBoost"], q4_models["HistGradientBoosting"],
        X_train, y_train, X_val, y_val, num_cols, cat_cols
    )

    # Q4e: Unified validation comparison (metrics, timing) & feature importance
    evaluate_and_compare_models(q4_models, X_train, y_train, X_val, y_val)
    analyze_feature_importance(
        q4_models["Random Forest"], q4_models["HistGradientBoosting"],
        X_val, y_val, num_cols, cat_cols
    )

    print(f"\nQ4 tamamlandı. Modeller kaydedildi: {MODELS_DIR}")


if __name__ == "__main__":
    main()