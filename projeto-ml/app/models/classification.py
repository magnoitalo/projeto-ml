"""
Modelo de Classificação – Gravidade de Acidentes PRF
Bloco B: Classificação / Predição
"""

import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score

MODELS_DIR = Path("models_saved")
METRICS_FILE = MODELS_DIR / "metrics.json"
RANDOM_SEED = 42

# Colunas no formato datatran PRF
FEATURE_COLS = [
    "uf", "br", "km", "fase_dia", "sentido_via",
    "condicao_metereologica", "tipo_pista", "tracado_via",
    "uso_solo", "pessoas", "veiculos"
]
TARGET_COL = "classificacao_acidente"

# Mapeamento de variações de nomes de colunas entre versões do datatran
COLUMN_ALIASES = {
    "condicao_metereologica": ["condicao_metereologica", "condicao_meteorologica"],
    "classificacao_acidente": ["classificacao_acidente", "classificacao_acidente "],
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nomes de colunas: minúsculo, sem espaços extras."""
    df.columns = [c.strip().lower() for c in df.columns]

    # Resolve aliases
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df.columns and canonical not in df.columns:
                df.rename(columns={alias: canonical}, inplace=True)
    return df


def preprocess(df: pd.DataFrame):
    df = _normalize_columns(df)

    # Remove dados pessoais identificáveis (LGPD)
    for col in ["nome", "cpf", "cnh", "numero_boletim"]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    # Verifica colunas disponíveis
    available = [c for c in FEATURE_COLS if c in df.columns]
    if TARGET_COL not in df.columns:
        raise ValueError(
            f"Coluna target '{TARGET_COL}' não encontrada.\n"
            f"Colunas disponíveis: {list(df.columns)}"
        )

    df = df[available + [TARGET_COL]].dropna()

    encoders = {}
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders, available


def train(df: pd.DataFrame) -> dict:
    MODELS_DIR.mkdir(exist_ok=True)

    df_clean, encoders, used_cols = preprocess(df)
    X = df_clean.drop(columns=[TARGET_COL])
    y = df_clean[TARGET_COL]

    print(f"✅ Treinando com {len(df_clean):,} registros | {len(used_cols)} features | {y.nunique()} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # Baseline obrigatório: Regressão Logística
    print("⏳ Treinando baseline (Regressão Logística)...")
    baseline = LogisticRegression(max_iter=500, random_state=RANDOM_SEED)
    baseline.fit(X_train_s, y_train)
    baseline_acc = accuracy_score(y_test, baseline.predict(X_test_s))
    print(f"   Baseline: {baseline_acc:.2%}")

    # Modelo refinado: Random Forest
    print("⏳ Treinando Random Forest (pode demorar 1-2 min)...")
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    rf_cv = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy").mean()
    print(f"   Random Forest: {rf_acc:.2%} | CV-5: {rf_cv:.2%}")

    # Salvar artefatos
    joblib.dump(rf, MODELS_DIR / "model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(encoders, MODELS_DIR / "encoders.joblib")
    joblib.dump(used_cols, MODELS_DIR / "feature_cols.joblib")

    metrics = {
    "random_seed": RANDOM_SEED,
    "n_registros": int(len(df_clean)),
    "features_usadas": used_cols,
    "classes": [str(c) for c in df_clean[TARGET_COL].unique()],
    "baseline_logistic_regression": round(float(baseline_acc), 4),
    "random_forest_accuracy": round(float(rf_acc), 4),
    "random_forest_cv5_mean": round(float(rf_cv), 4),
    "report": classification_report(y_test, rf.predict(X_test), output_dict=True),
}

    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("✅ Modelo salvo em models_saved/")
    return metrics


def predict(features: dict) -> dict:
    model = joblib.load(MODELS_DIR / "model.joblib")
    encoders = joblib.load(MODELS_DIR / "encoders.joblib")
    used_cols = joblib.load(MODELS_DIR / "feature_cols.joblib")

    df = pd.DataFrame([features])
    # Mantém apenas colunas que o modelo conhece
    df = df[[c for c in used_cols if c in df.columns]]

    for col, le in encoders.items():
        if col in df.columns:
            try:
                df[col] = le.transform(df[col].astype(str))
            except ValueError:
                df[col] = 0  # valor desconhecido → classe 0

    pred = model.predict(df)[0]
    proba = model.predict_proba(df)[0]
    classes = model.classes_

    return {
        "prediction": str(pred),
        "probabilities": {str(c): round(float(p), 4) for c, p in zip(classes, proba)},
    }
