from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path("data/churn.csv")
MODEL_PATH = Path("models/churn_model.joblib")

def make_synthetic_data(n: int = 4000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "CustomerId": np.arange(15600001, 15600001 + n),
        "Surname": [f"Cust_{i}" for i in range(n)],
        "CreditScore": np.clip(rng.normal(650, 95, n), 350, 850).round(0),
        "Geography": rng.choice(["France", "Germany", "Spain"], n, p=[0.5, 0.25, 0.25]),
        "Gender": rng.choice(["Female", "Male"], n, p=[0.45, 0.55]),
        "Age": np.clip(rng.normal(39, 10, n), 18, 80).round(0),
        "Tenure": rng.integers(0, 11, n),
        "Balance": np.round(rng.exponential(75000, n), 2),
        "NumOfProducts": rng.choice([1, 2, 3, 4], n, p=[0.5, 0.44, 0.04, 0.02]),
        "HasCrCard": rng.choice([0, 1], n, p=[0.3, 0.7]),
        "IsActiveMember": rng.choice([0, 1], n, p=[0.48, 0.52]),
        "EstimatedSalary": np.round(rng.uniform(15000, 190000, n), 2),
    })
    logit = (
        -2.2
        + 0.045 * (df["Age"] - 38)
        + 0.55 * (df["Geography"] == "Germany").astype(float)
        - 0.85 * df["IsActiveMember"]
        + 0.45 * (df["NumOfProducts"] >= 3).astype(float)
        + 0.000003 * df["Balance"]
    )
    df["Exited"] = (rng.random(n) < (1 / (1 + np.exp(-logit)))).astype(int)
    return df

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["CustomerId", "Surname"]:
        if col in out.columns:
            out = out.drop(columns=[col])
    out["Balance_Salary_Ratio"] = out["Balance"] / (out["EstimatedSalary"] + 1.0)
    out["Product_Density"] = out["NumOfProducts"] / (out["Tenure"] + 1.0)
    out["Engagement_Product"] = out["IsActiveMember"] * out["NumOfProducts"]
    out["Age_Tenure"] = out["Age"] * (out["Tenure"] + 1.0)
    return out

def main() -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else make_synthetic_data()
    if not DATA_PATH.exists():
        raw.to_csv(DATA_PATH, index=False)
    df = add_features(raw)
    X = df.drop(columns=["Exited"])
    y = df["Exited"].astype(int)
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Geography", "Gender"]),
        ("num", StandardScaler(), [c for c in X.columns if c not in ["Geography", "Gender"]]),
    ])
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "DecisionTree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    best_name, best_pipe, best_auc, metrics = "", None, -1.0, {}
    for name, clf in candidates.items():
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        auc = roc_auc_score(y_test, proba)
        metrics[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "recall": round(recall_score(y_test, pred, zero_division=0), 4),
            "f1": round(f1_score(y_test, pred, zero_division=0), 4),
            "roc_auc": round(auc, 4),
        }
        if auc > best_auc:
            best_auc, best_name, best_pipe = auc, name, pipe
    joblib.dump({"model_name": best_name, "pipeline": best_pipe, "metrics": metrics}, MODEL_PATH)
    print(f"Saved {MODEL_PATH} | Best: {best_name}")

if __name__ == "__main__":
    main()
