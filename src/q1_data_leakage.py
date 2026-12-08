import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

from config import (
    RANDOM_SEED, DATA_RAW_DIR, DATA_PROC_DIR, FIGURES_DIR, TABLES_DIR
)
from utils import log_environment, save_figure, save_table

#Q1c (leakage-safe ön işleme pipeline'ı)
def build_preprocessor(num_cols, cat_cols, scale_numeric=True):
    """Leakage-safe preprocessing pipeline (fit strictly on training folds)."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", Pipeline(cat_steps), cat_cols),
        ],
        remainder="drop",
    )

#Q1a (veri denetimi) ve Q1e (denetim tablosu)
def audit_dataset(df, target_col="y"):
    """Q1a & Q1e: Produce dataset audit table and summary diagnostics."""
    rows = []
    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        pct_missing = 100.0 * n_missing / len(df)
        n_unique = int(s.nunique(dropna=True))
        dtype = str(s.dtype)
        note = ""

        if col == "duration":
            note = "POST-OUTCOME LEAKAGE (unknown before call; dropped from clean pipeline)"
        elif col == "pdays":
            neg_cnt = int((s == -1).sum())
            note = f"Sentinel value -1 (not previously contacted): {neg_cnt} rows"
        elif col == "balance":
            neg_cnt = int((s < 0).sum())
            note = f"Negative balances (overdraft): {neg_cnt} rows; right-skewed"
        elif col == "poutcome":
            note = "High missingness (~82% unknown); informative missing category"
        elif col == "contact":
            note = "Moderate missingness (~29% unknown)"
        elif col == target_col:
            note = "Binary target variable (yes/no)"

        rows.append({
            "Feature": col,
            "Dtype": dtype,
            "Missing_Count": n_missing,
            "Missing_Pct": round(pct_missing, 2),
            "Unique_Values": n_unique,
            "Audit_Note": note,
        })

    audit_df = pd.DataFrame(rows)
    n_dups = int(df.duplicated().sum())
    class_counts = df[target_col].value_counts()
    class_props = df[target_col].value_counts(normalize=True) * 100

    print("\n=== Q1a: DATASET AUDIT (Bank Marketing) ===")
    print(f"Shape: {df.shape} | Exact Duplicates: {n_dups}")
    print("Class Distribution:")
    for cls in class_counts.index:
        print(f"  {cls}: {class_counts[cls]} ({class_props[cls]:.2f}%)")

    save_table(
        audit_df,
        TABLES_DIR / "q1_dataset_audit.csv",
        TABLES_DIR / "q1_dataset_audit.tex",
    )
    return audit_df

#Q1b (Stratified vs. Random kıyaslama ve sabit 60/20/20 bölme)
def compare_sampling_methods(y, n_trials=50):
    """Q1b: Quantify class-proportion deviations for Stratified vs Random splits."""
    full_pos_rate = y.mean()
    records = []

    for mode in ["Stratified", "Random"]:
        devs = []
        for seed in range(RANDOM_SEED, RANDOM_SEED + n_trials):
            strat = y if mode == "Stratified" else None
            _, y_tmp = train_test_split(
                y, test_size=0.20, random_state=seed, stratify=strat
            )
            devs.append(abs(y_tmp.mean() - full_pos_rate))
        records.append({
            "Sampling_Method": mode,
            "Full_Pos_Rate": full_pos_rate,
            "Mean_Abs_Deviation": np.mean(devs),
            "Max_Abs_Deviation": np.max(devs),
            "Std_Deviation": np.std(devs),
        })

    comp_df = pd.DataFrame(records)
    print(f"\n=== Q1b: STRATIFIED VS RANDOM SAMPLING ({n_trials} trials, 20% test) ===")
    print(comp_df.to_string(index=False))
    save_table(
        comp_df,
        TABLES_DIR / "q1_sampling_comparison.csv",
        TABLES_DIR / "q1_sampling_comparison.tex",
    )
    return comp_df

#Q1d (duration ile kontrollü leakage deneyi)
def controlled_leakage_demo(X_train_clean, X_train_leaked, y_train, num_cols, cat_cols):
    """Q1d: Compare valid leakage-safe CV vs deliberately invalid leakage CV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    scoring = {"f1_macro": "f1_macro", "roc_auc": "roc_auc"}

    # 1. VALID PIPELINE: No post-outcome 'duration', preprocessing fit strictly inside CV folds
    valid_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols, scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    valid_res = cross_validate(valid_pipe, X_train_clean, y_train, cv=cv, scoring=scoring)

    # 2. INVALID_LEAKAGE_DEMO (FOR DEMONSTRATION ONLY):
    # Includes post-outcome 'duration' (only known after the call finishes)
    leaked_num_cols = num_cols + ["duration"]
    invalid_pipe = Pipeline([
        ("prep", build_preprocessor(leaked_num_cols, cat_cols, scale_numeric=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)),
    ])
    invalid_res = cross_validate(invalid_pipe, X_train_leaked, y_train, cv=cv, scoring=scoring)

    res_df = pd.DataFrame([
        {
            "Procedure": "Valid Leakage-Safe Pipeline (no 'duration')",
            "CV_Macro_F1_Mean": valid_res["test_f1_macro"].mean(),
            "CV_Macro_F1_Std": valid_res["test_f1_macro"].std(),
            "CV_ROC_AUC_Mean": valid_res["test_roc_auc"].mean(),
            "CV_ROC_AUC_Std": valid_res["test_roc_auc"].std(),
        },
        {
            "Procedure": "INVALID_LEAKAGE_DEMO (with post-outcome 'duration')",
            "CV_Macro_F1_Mean": invalid_res["test_f1_macro"].mean(),
            "CV_Macro_F1_Std": invalid_res["test_f1_macro"].std(),
            "CV_ROC_AUC_Mean": invalid_res["test_roc_auc"].mean(),
            "CV_ROC_AUC_Std": invalid_res["test_roc_auc"].std(),
        },
    ])

    print("\n=== Q1d: CONTROLLED LEAKAGE DEMONSTRATION (5-Fold CV on Train) ===")
    print(res_df.to_string(index=False))
    save_table(
        res_df,
        TABLES_DIR / "q1_leakage_demo.csv",
        TABLES_DIR / "q1_leakage_demo.tex",
    )
    return res_df

#Q1e (deney protokolü şeması)
def draw_protocol_diagram(n_total, n_train, n_val, n_test):
    """Q1e: Generate experimental-protocol diagram."""
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.5)
    ax.axis("off")

    boxes = [
        (0.2, 1.75, 2.0, 1.15, f"Raw Dataset\nBank Marketing\nN={n_total:,}\n(drop 'duration')", "#DCEEFB"),
        (2.7, 2.75, 2.3, 1.15, f"Train + Val Pool (80%)\nStratified (Seed={RANDOM_SEED})\nTrain={n_train:,} | Val={n_val:,}", "#D4EDDA"),
        (2.7, 0.65, 2.3, 1.15, f"Untouched Test Set (20%)\nStratified (Seed={RANDOM_SEED})\nTest={n_test:,}\nLOCKED UNTIL Q5e", "#F8D7DA"),
        (5.55, 2.75, 2.2, 1.15, "Leakage-Safe Pipeline\nFit on Train Fold Only\n(Impute, Scale, OHE)", "#FFF3CD"),
        (8.2, 2.75, 2.1, 1.15, "Development (Q2, Q4, Q5)\nCV/Val Tuning, Error,\nRobustness & Selection", "#E2E3E5"),
        (8.2, 0.65, 2.1, 1.15, "Final One-Time\nTest Evaluation (Q5e)\n(Frozen Candidates)", "#F5C6CB"),
    ]

    for x, y, w, h, text, color in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08",
            facecolor=color, edgecolor="#333333", linewidth=1.2
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.3, weight="bold")

    arrows = [
        ((2.2, 2.5), (2.7, 3.25)),
        ((2.2, 2.15), (2.7, 1.25)),
        ((5.0, 3.32), (5.55, 3.32)),
        ((7.75, 3.32), (8.2, 3.32)),
        ((9.25, 2.75), (9.25, 1.80)),
        ((5.0, 1.22), (8.2, 1.22)),
    ]
    for start, end in arrows:
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333")
        )

    ax.set_title(
        f"Leakage-Safe Experimental Protocol — Bank Marketing (Seed={RANDOM_SEED})",
        fontsize=11, weight="bold"
    )
    save_figure(fig, FIGURES_DIR / "q1_experimental_protocol.png")
    print(f"\nProtokol diyagramı kaydedildi: {FIGURES_DIR / 'q1_experimental_protocol.png'}")


def main():
    log_environment(TABLES_DIR / "env_info.txt")

    df = pd.read_csv(DATA_RAW_DIR / "bank_marketing.csv")
    audit_dataset(df, target_col="y")

    # Drop exact duplicates before splitting (if any exist)
    df_clean = df.drop_duplicates().reset_index(drop=True)
    print(f"\nDuplicate temizliği sonrası satır sayısı: {len(df_clean)}")

    y = (df_clean["y"] == "yes").astype(int)
    X_full = df_clean.drop(columns=["y"])

    # Q1b: Stratified vs Random sampling comparison
    compare_sampling_methods(y, n_trials=50)

    # Fixed 60% Train / 20% Val / 20% Test Stratified Split (Seed = 51)
    X_trainval, X_test_full, y_trainval, y_test = train_test_split(
        X_full, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )
    X_train_full, X_val_full, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, random_state=RANDOM_SEED, stratify=y_trainval
    )

    # Drop post-outcome leakage column 'duration' from all clean modeling splits
    X_train = X_train_full.drop(columns=["duration"])
    X_val = X_val_full.drop(columns=["duration"])
    X_test = X_test_full.drop(columns=["duration"])

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    print(f"\nSabit Split Boyutları (Seed={RANDOM_SEED}) -> "
          f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"Temiz Sayısal Sütunlar ({len(num_cols)}): {num_cols}")
    print(f"Temiz Kategorik Sütunlar ({len(cat_cols)}): {cat_cols}")

    # Save fixed leakage-free splits for Q2, Q4, Q5
    for name, X_part, y_part in [
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        out = X_part.copy()
        out["target"] = y_part.values
        out.to_csv(DATA_PROC_DIR / f"bank_{name}.csv", index=False)

    # Q1d: Controlled leakage demo strictly on training data (test untouched)
    controlled_leakage_demo(X_train, X_train_full, y_train, num_cols, cat_cols)

    # Q1e: Protocol diagram
    draw_protocol_diagram(len(df_clean), len(X_train), len(X_val), len(X_test))


if __name__ == "__main__":
    main()
