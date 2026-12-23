#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kaggle Titanic: leakage-safe feature engineering, model comparison, submission.

Put this file in the same folder as train.csv and test.csv, then run:
    python titanic_advanced.py

Or specify a data folder:
    python titanic_advanced.py --data-dir /path/to/Titanic

Dependencies:
    pip install pandas numpy scikit-learn

Outputs (created beside the CSV files):
    submission.csv             Kaggle-ready predictions
    titanic_model_report.txt   cross-validation and holdout report

The original CSV files are never modified. Missing-value handling, scaling and
categorical encoding are fitted inside sklearn Pipelines to avoid data leakage.
"""

from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
TARGET = "Survived"
REQUIRED_TRAIN_COLUMNS = {
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp",
    "Parch", "Ticket", "Fare", "Cabin", "Embarked",
}
REQUIRED_TEST_COLUMNS = REQUIRED_TRAIN_COLUMNS - {"Survived"}


def extract_ticket_prefix(ticket: object) -> str:
    """Reduce a ticket string to a compact categorical prefix."""
    text = str(ticket).upper().strip()
    prefix = re.sub(r"[0-9./\s]", "", text)
    return prefix if prefix else "NUM"


def engineer_features(
    train_raw: pd.DataFrame, test_raw: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create useful, reproducible features from the passenger manifests.

    Ticket/surname group counts are derived from passenger metadata in both files;
    no survival labels from test.csv are used or available.
    """
    train_n = len(train_raw)
    combined = pd.concat(
        [train_raw.drop(columns=[TARGET], errors="ignore"), test_raw],
        axis=0,
        ignore_index=True,
        sort=False,
    ).copy()

    # Name-derived information: titles often capture age/social-status information.
    surname = combined["Name"].astype(str).str.split(",", n=1).str[0].str.strip()
    combined["Surname"] = surname.replace("", "Unknown")
    title = combined["Name"].astype(str).str.extract(r",\s*([^.]*)\.", expand=False)
    title = title.fillna("Rare").str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    combined["Title"] = title.where(title.isin({"Mr", "Mrs", "Miss", "Master"}), "Rare")
    combined["NameLength"] = combined["Name"].fillna("").astype(str).str.len()

    # Passenger group sizes, calculated without using the target.
    ticket_text = combined["Ticket"].fillna("Unknown").astype(str).str.strip()
    combined["TicketGroupSize"] = ticket_text.map(ticket_text.value_counts()).astype(int)
    combined["SurnameGroupSize"] = combined["Surname"].map(
        combined["Surname"].value_counts()
    ).astype(int)

    # Family composition.
    combined["FamilySize"] = (
        combined["SibSp"].fillna(0) + combined["Parch"].fillna(0) + 1
    )
    combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)
    combined["FamilySizeGroup"] = np.select(
        [combined["FamilySize"] == 1, combined["FamilySize"].between(2, 4)],
        ["Alone", "Small"],
        default="Large",
    )

    # Cabin: the exact cabin field is too sparse, but its deck/availability can help.
    cabin = combined["Cabin"]
    combined["Deck"] = cabin.fillna("Unknown").astype(str).str[0]
    combined["HasCabin"] = cabin.notna().astype(int)

    # Ticket and fare features.
    combined["TicketPrefix"] = ticket_text.map(extract_ticket_prefix)
    combined["FarePerTicket"] = combined["Fare"] / combined["TicketGroupSize"].replace(0, 1)
    combined["FarePerPerson"] = combined["Fare"] / combined["FamilySize"].replace(0, 1)
    combined["LogFare"] = np.log1p(combined["Fare"].clip(lower=0))
    combined["FareMissing"] = combined["Fare"].isna().astype(int)

    # Missingness can carry useful information.
    combined["AgeMissing"] = combined["Age"].isna().astype(int)
    combined["EmbarkedMissing"] = combined["Embarked"].isna().astype(int)
    combined["IsChild"] = combined["Age"].lt(16).fillna(False).astype(int)
    combined["IsMother"] = (
        (combined["Sex"].astype(str).str.lower() == "female")
        & (combined["Parch"].fillna(0) > 0)
        & (combined["Age"] > 18)
        & (combined["Title"] == "Mrs")
    ).astype(int)

    # Keep both the numeric class and a categorical representation.
    combined["PclassCategory"] = combined["Pclass"].astype("Int64").astype(str)

    # Remove identifiers and raw high-cardinality text columns.
    combined.drop(
        columns=["PassengerId", "Name", "Surname", "Ticket", "Cabin"],
        inplace=True,
        errors="ignore",
    )

    train_features = combined.iloc[:train_n].reset_index(drop=True)
    test_features = combined.iloc[train_n:].reset_index(drop=True)
    return train_features, test_features


def make_one_hot_encoder() -> OneHotEncoder:
    """Support both newer and older scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", make_one_hot_encoder()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def make_candidate_models() -> Dict[str, object]:
    """A varied model set plus a soft-voting ensemble."""
    return {
        "SoftVotingEnsemble": VotingClassifier(
            estimators=[
                (
                    "extra_trees",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        min_samples_split=4,
                        min_samples_leaf=2,
                        max_features="sqrt",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
                (
                    "gradient_boosting",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        learning_rate=0.04,
                        max_depth=2,
                        min_samples_leaf=4,
                        subsample=0.85,
                        max_features="sqrt",
                        random_state=RANDOM_STATE,
                    ),
                ),
                (
                    "hist_gradient_boosting",
                    HistGradientBoostingClassifier(
                        max_iter=180,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        min_samples_leaf=15,
                        l2_regularization=2.0,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ],
            voting="soft",
            weights=[1, 1, 1],
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=15,
            l2_regularization=2.0,
            random_state=RANDOM_STATE,
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=4,
            subsample=0.85,
            max_features="sqrt",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "SVC": SVC(C=1.5, kernel="rbf", gamma="scale", probability=True),
        "LogisticRegression": LogisticRegression(C=0.7, max_iter=4000),
    }


def make_pipeline(model: object, X_reference: pd.DataFrame) -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(X_reference)),
            ("model", model),
        ]
    )


def print_missing_report(train: pd.DataFrame, test: pd.DataFrame) -> None:
    print("\nMissing values in train.csv:")
    print(train.isna().sum().to_string())
    print("\nMissing values in test.csv:")
    print(test.isna().sum().to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Titanic model and create submission.csv")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Folder containing train.csv and test.csv (default: script folder).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.expanduser().resolve()
    train_path = data_dir / "train.csv"
    test_path = data_dir / "test.csv"
    submission_path = data_dir / "submission.csv"
    report_path = data_dir / "titanic_model_report.txt"

    if not train_path.exists() or not test_path.exists():
        print(
            "ERROR: train.csv and test.csv must both exist in: " + str(data_dir),
            file=sys.stderr,
        )
        return 1

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    missing_train_cols = REQUIRED_TRAIN_COLUMNS - set(train.columns)
    missing_test_cols = REQUIRED_TEST_COLUMNS - set(test.columns)
    if missing_train_cols or missing_test_cols:
        if missing_train_cols:
            print(f"ERROR: train.csv is missing columns: {sorted(missing_train_cols)}", file=sys.stderr)
        if missing_test_cols:
            print(f"ERROR: test.csv is missing columns: {sorted(missing_test_cols)}", file=sys.stderr)
        return 1

    if train[TARGET].isna().any():
        print("ERROR: train.csv contains missing Survived labels.", file=sys.stderr)
        return 1
    if not set(train[TARGET].unique()).issubset({0, 1}):
        print("ERROR: Survived must contain only 0 and 1.", file=sys.stderr)
        return 1
    if train["PassengerId"].duplicated().any() or test["PassengerId"].duplicated().any():
        print("ERROR: duplicate PassengerId values were found.", file=sys.stderr)
        return 1

    y = train[TARGET].astype(int)
    if y.nunique() != 2:
        print("ERROR: train.csv must contain both survival classes (0 and 1).", file=sys.stderr)
        return 1

    print("=" * 68)
    print("TITANIC - DATA CHECK AND MODEL TRAINING")
    print("=" * 68)
    print(f"train.csv: {train.shape[0]} rows x {train.shape[1]} columns")
    print(f"test.csv : {test.shape[0]} rows x {test.shape[1]} columns")
    print(f"Survival distribution: {y.value_counts().sort_index().to_dict()} (0=No, 1=Yes)")
    print_missing_report(train, test)

    X, X_test = engineer_features(train, test)
    if list(X.columns) != list(X_test.columns):
        print("ERROR: engineered train/test columns do not match.", file=sys.stderr)
        return 1

    # Reserve a stratified holdout for a local performance estimate.
    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = make_candidate_models()
    scores = []

    print("\n5-fold stratified cross-validation on the 80% development split:")
    for name, model in candidates.items():
        pipeline = make_pipeline(model, X_train)
        try:
            fold_scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="accuracy",
                n_jobs=1,
                error_score="raise",
            )
        except Exception as exc:
            print(f"  {name:24s} FAILED: {type(exc).__name__}: {exc}")
            continue

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))
        # Slightly penalize unstable estimates to avoid choosing a noisy model.
        selection_score = mean_score - 0.10 * std_score
        scores.append((selection_score, mean_score, std_score, name, model))
        print(
            f"  {name:24s} accuracy={mean_score:.4f} "
            f"(+/- {std_score:.4f}); selection={selection_score:.4f}"
        )

    if not scores:
        print("ERROR: none of the candidate models could be trained.", file=sys.stderr)
        return 1

    scores.sort(key=lambda item: item[0], reverse=True)
    _, best_cv_mean, best_cv_std, best_name, best_model = scores[0]

    # One final evaluation on data not used to fit or choose the model.
    validation_pipeline = make_pipeline(best_model, X_train)
    validation_pipeline.fit(X_train, y_train)
    validation_predictions = np.asarray(validation_pipeline.predict(X_valid)).astype(int)
    validation_accuracy = float(accuracy_score(y_valid, validation_predictions))

    gender_baseline = (X_valid["Sex"].astype(str).str.lower() == "female").astype(int)
    baseline_accuracy = float(accuracy_score(y_valid, gender_baseline))

    print("\nSelected model:", best_name)
    print(f"Mean CV accuracy:       {best_cv_mean:.4f} (+/- {best_cv_std:.4f})")
    print(f"Holdout accuracy:       {validation_accuracy:.4f}")
    print(f"Gender-only baseline:   {baseline_accuracy:.4f}")
    print("\nHoldout classification report:")
    print(classification_report(y_valid, validation_predictions, digits=4, zero_division=0))
    print("Holdout confusion matrix [ [TN, FP], [FN, TP] ]:")
    print(confusion_matrix(y_valid, validation_predictions))

    # Refit the selected model on all labeled passengers, then predict the 418 test rows.
    final_pipeline = make_pipeline(best_model, X)
    final_pipeline.fit(X, y)
    test_predictions = np.asarray(final_pipeline.predict(X_test)).astype(int).reshape(-1)

    submission = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"].astype(int).to_numpy(),
            "Survived": test_predictions,
        }
    )

    # Strict submission checks.
    if list(submission.columns) != ["PassengerId", "Survived"]:
        raise RuntimeError("Submission must contain exactly PassengerId and Survived columns.")
    if len(submission) != len(test):
        raise RuntimeError("Submission row count does not match test.csv.")
    if not submission["Survived"].isin([0, 1]).all():
        raise RuntimeError("Submission predictions must be binary 0/1 values.")
    if submission["PassengerId"].duplicated().any():
        raise RuntimeError("Submission contains duplicate PassengerId values.")

    if len(test) == 418:
        print("\nOfficial test-set size check: PASS (418 passengers).")
    else:
        print(f"\nNOTE: test.csv has {len(test)} rows; official Kaggle Titanic test has 418 rows.")

    submission.to_csv(submission_path, index=False)

    report_lines = [
        "TITANIC MODEL REPORT",
        "=" * 60,
        f"scikit-learn version: {sklearn.__version__}",
        f"Training rows: {len(train)}",
        f"Test rows: {len(test)}",
        f"Selected model: {best_name}",
        f"Mean 5-fold CV accuracy (80% development split): {best_cv_mean:.6f}",
        f"CV standard deviation: {best_cv_std:.6f}",
        f"Holdout accuracy (20% untouched split): {validation_accuracy:.6f}",
        f"Gender-only baseline holdout accuracy: {baseline_accuracy:.6f}",
        "",
        "Model comparison (sorted by stability-adjusted CV score):",
    ]
    for selection_score, mean_score, std_score, name, _ in scores:
        report_lines.append(
            f"{name}: CV={mean_score:.6f}, std={std_score:.6f}, selection={selection_score:.6f}"
        )
    report_lines += [
        "",
        "Holdout classification report:",
        classification_report(y_valid, validation_predictions, digits=4, zero_division=0),
        "Holdout confusion matrix [ [TN, FP], [FN, TP] ]:",
        str(confusion_matrix(y_valid, validation_predictions)),
        "",
        f"Submission rows: {len(submission)}",
        f"Submission columns: {list(submission.columns)}",
        f"Predicted class counts: {submission['Survived'].value_counts().sort_index().to_dict()}",
        f"Submission file: {submission_path}",
        "",
        "Note: holdout accuracy is a local estimate, not the Kaggle public leaderboard score.",
    ]
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"\nCreated submission: {submission_path}")
    print(f"Created report:     {report_path}")
    print("Submission preview:")
    print(submission.head(10).to_string(index=False))
    print("\nPrediction counts:")
    print(submission["Survived"].value_counts().sort_index().rename(index={0: "Died (0)", 1: "Survived (1)"}))
    print("\nAll checks passed. Upload submission.csv to the Titanic competition.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
