from __future__ import annotations

from pathlib import Path
import json
from typing import Dict, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"

FEATURE_COLUMNS = [
    "branch",
    "college_tier",
    "cgpa",
    "backlogs",
    "coding_skills",
    "dsa_score",
    "ml_knowledge",
    "system_design",
    "aptitude_score",
    "communication_skills",
    "internships",
    "projects_count",
    "certifications",
    "hackathons",
    "open_source_contributions",
    "extracurricular_activities",
]

DROP_COLUMNS_IF_PRESENT = ["salary_package", "salary", "package", "ctc"]

TARGET_CANDIDATES = ["status", "placed", "placement", "target", "label", "output"]

def _make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    rename_map = {
    "college_tier": "college_tier",
    "college_tier.": "college_tier",

    "coding_skill": "coding_skills",
    "coding_skills": "coding_skills",

    "dsa": "dsa_score",

    "ml": "ml_knowledge",

    "system_design": "system_design",

    "aptitude": "aptitude_score",

    "communication": "communication_skills",

    "open_source": "open_source_contributions",

    "extracurricular": "extracurricular_activities",
    "extracurriculars": "extracurricular_activities",
    "extracurricular_activities": "extracurricular_activities",

    "internship": "internships",

    "projects": "projects_count",

    "certification": "certifications",

    "hackathon": "hackathons",

    "salarypackage": "salary_package",
    "salary_package": "salary_package",
    "salary_package_lpa": "salary_package",

    "placement_status": "status",
}
    df = df.rename(columns=rename_map)
    return df

def _find_target_column(df: pd.DataFrame, target_column: str | None = None) -> str:
    if target_column and target_column in df.columns:
        return target_column
    for candidate in TARGET_CANDIDATES:
        if candidate in df.columns:
            return candidate
    raise ValueError(
        f"Target column not found. Update TARGET_COLUMN in scripts/train_model.py. Available columns: {list(df.columns)}"
    )

def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = [c for c in X.columns if c not in ["branch", "college_tier"]]
    categorical_features = [c for c in X.columns if c in ["branch", "college_tier"]]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_ohe()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

def _get_models() -> Dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=3000),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "svm": SVC(kernel="linear"),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "naive_bayes": GaussianNB(),
    }

def train_from_csv(csv_path: Path, target_column: str | None = None) -> Dict[str, Any]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df = _normalize_columns(df)

    for col in DROP_COLUMNS_IF_PRESENT:
        if col in df.columns:
            df = df.drop(columns=[col])

    target_col = _find_target_column(df, target_column)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not in dataframe.")

    df = df.dropna(subset=[target_col]).copy()

    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(
            "Your CSV is missing required feature columns: "
            f"{missing_features}\nAvailable columns: {list(df.columns)}"
        )

    X = df[FEATURE_COLUMNS].copy()
    y = df[target_col].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    preprocessor = _build_preprocessor(X_train)
    models = _get_models()

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    best_name = None
    best_accuracy = -1.0
    best_pipeline = None

    for name, model in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        results[name] = {
            "accuracy": float(acc),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
        }

        if acc > best_accuracy:
            best_accuracy = acc
            best_name = name
            best_pipeline = pipeline

        joblib.dump(pipeline, ARTIFACT_DIR / f"{name}.joblib")

    assert best_pipeline is not None and best_name is not None

    joblib.dump(best_pipeline, ARTIFACT_DIR / "best_model.joblib")

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "target_column": target_col,
        "best_model_name": best_name,
        "best_accuracy": best_accuracy,
        "label_classes": label_encoder.classes_.tolist(),
        "model_results": results,
    }
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    joblib.dump(label_encoder, ARTIFACT_DIR / "label_encoder.joblib")

    return metadata

def load_artifacts() -> Tuple[Any, Dict[str, Any], LabelEncoder]:
    best_model = joblib.load(ARTIFACT_DIR / "best_model.joblib")
    metadata = json.loads((ARTIFACT_DIR / "metadata.json").read_text(encoding="utf-8"))
    label_encoder = joblib.load(ARTIFACT_DIR / "label_encoder.joblib")
    return best_model, metadata, label_encoder

def predict_single(model, label_encoder: LabelEncoder, input_dict: Dict[str, Any]) -> str:
    df = pd.DataFrame([input_dict], columns=FEATURE_COLUMNS)
    raw_pred = model.predict(df)[0]
    return str(label_encoder.inverse_transform([raw_pred])[0])
