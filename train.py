from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(numeric_columns: list[str], categorical_columns: list[str]) -> Pipeline:
    numeric_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_preprocess = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_preprocess, numeric_columns),
            ("cat", categorical_preprocess, categorical_columns),
        ]
    )
    return Pipeline(steps=[("preprocess", preprocess), ("model", LinearRegression())])


def train(data_path: Path, target: str, out_path: Path, test_size: float, random_state: int) -> None:
    df = pd.read_csv(data_path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is not in dataset columns: {list(df.columns)}")

    X = df.drop(columns=[target])
    y = df[target]
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    model = build_pipeline(numeric_columns, categorical_columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    print(f"model_path={out_path}")
    print(f"mae={mae:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train baseline regression model.")
    parser.add_argument("--data", required=True, type=Path, help="CSV path for training data.")
    parser.add_argument("--target", required=True, help="Target column name.")
    parser.add_argument("--out", default=Path("artifacts/model.joblib"), type=Path, help="Output model path.")
    parser.add_argument("--test-size", default=0.2, type=float, help="Test set ratio.")
    parser.add_argument("--random-state", default=42, type=int, help="Random seed for split.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.data, args.target, args.out, args.test_size, args.random_state)
