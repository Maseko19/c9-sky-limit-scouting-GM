import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARQUET_PATH = PROJECT_ROOT / "data" / "c9_kills_features.parquet"
CSV_PATH = PROJECT_ROOT / "data" / "c9_kills_features.csv"
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "round_coach_rf.joblib"
SUMMARY_PATH = PROJECT_ROOT / "artifacts" / "coaching_summary.json"

GROUP_COL = "series_id"
TARGET_COL = "c9_round_kill_majority"

NUM_FEATURES = ["round_seq", "c9_first_kill", "c9_first_death"]
CAT_FEATURES = ["c9_side", "has_extreme_coord"]


def load_features() -> pd.DataFrame:
    if PARQUET_PATH.exists():
        return pd.read_parquet(PARQUET_PATH)
    if CSV_PATH.exists():
        return pd.read_csv(CSV_PATH)
    raise FileNotFoundError(f"Missing feature dataset at {PARQUET_PATH} or {CSV_PATH}")


def build_rounds(df: pd.DataFrame) -> pd.DataFrame:
    c9_df = df[(df["is_c9_killer"] == True) | (df["is_c9_victim"] == True)].copy()

    c9_df["c9_kill"] = (c9_df["is_c9_killer"] == True).astype(int)
    c9_df["c9_death"] = (c9_df["is_c9_victim"] == True).astype(int)
    c9_df["c9_fk"] = (c9_df["c9_first_kill"] == True).astype(int)
    c9_df["c9_fd"] = (c9_df["c9_first_death"] == True).astype(int)
    c9_df["c9_traded_death"] = (
        (c9_df["is_c9_victim"] == True) & (c9_df["is_traded"] == True)
    ).astype(int)

    rounds = (
        c9_df.groupby(["series_id", "game_id", "round_seq"], as_index=False)
        .agg(
            c9_side=("c9_side", "first"),
            c9_first_kill=("c9_fk", "max"),
            c9_first_death=("c9_fd", "max"),
            has_extreme_coord=("is_extreme_coord", "max"),
            c9_traded_deaths=("c9_traded_death", "sum"),
            c9_kills=("c9_kill", "sum"),
            c9_deaths=("c9_death", "sum"),
        )
    )
    rounds[TARGET_COL] = (rounds["c9_kills"] > rounds["c9_deaths"]).astype(int)
    return rounds


def build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUM_FEATURES),
        ("cat", cat_pipe, CAT_FEATURES),
    ])


def main() -> None:
    df = load_features()
    rounds = build_rounds(df)

    # Strictly non-leaky early/context inputs for X
    X = rounds[NUM_FEATURES + CAT_FEATURES].copy()
    for col in CAT_FEATURES:
        X[col] = X[col].astype("string").fillna("missing")

    y = rounds[TARGET_COL].astype(int)
    groups = rounds[GROUP_COL]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=8,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    hgb = HistGradientBoostingClassifier(
        max_iter=120, max_depth=5, learning_rate=0.05,
        class_weight="balanced", random_state=42
    )

    models = {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logreg_balanced": lr,
        "random_forest_balanced": rf,
        "hgb_balanced": hgb,
        "voting_soft_3": VotingClassifier(
            estimators=[("lr", lr), ("rf", rf), ("hgb", hgb)], voting="soft"
        ),
    }

    metrics_out: dict[str, dict[str, float]] = {}
    best_rf_pipe: Pipeline | None = None

    print(
        f"Rounds: {len(rounds)} | Train series: {groups.iloc[train_idx].nunique()} "
        f"({len(X_train)} rounds) | Test series: {groups.iloc[test_idx].nunique()} ({len(X_test)} rounds)"
    )

    for name, clf in models.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", clf)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]

        scores = {
            "acc": round(float(accuracy_score(y_test, preds)), 4),
            "prec": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "rec": round(float(recall_score(y_test, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        }
        metrics_out[name] = scores
        print(
            f"{name:22s} | acc={scores['acc']:.4f} | prec={scores['prec']:.4f} | "
            f"rec={scores['rec']:.4f} | f1={scores['f1']:.4f} | roc_auc={scores['roc_auc']:.4f}"
        )
        if name == "random_forest_balanced":
            best_rf_pipe = pipe

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if best_rf_pipe is not None:
        joblib.dump(
            {
                "pipeline": best_rf_pipe,
                "num_features": NUM_FEATURES,
                "cat_features": CAT_FEATURES,
                "target_col": TARGET_COL,
                "group_col": GROUP_COL,
            },
            ARTIFACT_PATH,
        )
        print(f"Saved model: {ARTIFACT_PATH}")

    summary = {
        "total_rounds": int(len(rounds)),
        "kill_majority_rate": round(float(y.mean()), 4),
        "first_kill_rate": round(float(rounds["c9_first_kill"].mean()), 4),
        "first_death_rate": round(float(rounds["c9_first_death"].mean()), 4),
        "avg_traded_deaths_per_round": round(float(rounds["c9_traded_deaths"].mean()), 4),
        "test_metrics": metrics_out,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved coaching summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()