from pathlib import Path
from datetime import datetime
import argparse
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# ==========================================
# MOTOVALUE AI - TRAINING & EVALUATION
# Dataset yang sudah ada tidak ditimpa secara default.
# Gunakan --regenerate-synthetic hanya jika memang ingin
# membuat ulang dataset demo sintetis.
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "motor_demo_sintetis.csv"
MODEL_PATH = MODEL_DIR / "motovalue_rf.pkl"
EVALUATION_PATH = MODEL_DIR / "model_evaluation.json"
PREDICTIONS_PATH = MODEL_DIR / "evaluation_predictions.csv"

FEATURES = [
    "merek", "model", "tahun", "cc", "kilometer", "transmisi"
]
TARGET = "harga"
REQUIRED_COLUMNS = FEATURES + [TARGET]

MOTOR_LIST = [
    ("Honda", "BeAT", 110, "CVT", 18000000),
    ("Honda", "Vario 125", 125, "CVT", 23000000),
    ("Honda", "Vario 160", 160, "CVT", 29000000),
    ("Honda", "Scoopy", 110, "CVT", 21000000),
    ("Yamaha", "Mio M3", 125, "CVT", 17000000),
    ("Yamaha", "NMAX", 155, "CVT", 32000000),
    ("Yamaha", "Aerox", 155, "CVT", 28000000),
]


def generate_synthetic_dataset():
    rng = np.random.default_rng(42)
    current_year = datetime.now().year
    rows = []

    for _ in range(700):
        brand, model_name, cc, transmission, base_price = MOTOR_LIST[
            rng.integers(0, len(MOTOR_LIST))
        ]

        year = int(rng.integers(2015, current_year))
        kilometer = int(rng.integers(1000, 100001))

        age = current_year - year
        depreciation = age * 950000
        mileage_effect = (kilometer / 1000) * 35000
        random_noise = rng.normal(0, 900000)

        price = base_price - depreciation - mileage_effect + random_noise
        price = max(4000000, price)

        rows.append({
            "merek": brand,
            "model": model_name,
            "tahun": year,
            "cc": cc,
            "kilometer": kilometer,
            "transmisi": transmission,
            "harga": int(round(price, -4))
        })

    df = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    df.to_csv(DATASET_PATH, index=False)
    print(f"Dataset sintetis dibuat: {DATASET_PATH}")
    return df


def load_dataset(regenerate=False):
    if regenerate:
        return generate_synthetic_dataset(), "SINTETIS / DEMO"

    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH)
        missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
        if missing:
            raise ValueError(
                "Dataset memiliki kolom yang belum sesuai: " + ", ".join(missing)
            )
        if df.empty:
            raise ValueError("Dataset kosong. Isi dataset sebelum training.")
        print(f"Memakai dataset yang sudah ada: {DATASET_PATH}")
        return df[REQUIRED_COLUMNS].copy(), "SINTETIS / DEMO"

    print("Dataset belum ada. Membuat dataset demo sintetis pertama kali.")
    return generate_synthetic_dataset(), "SINTETIS / DEMO"


def main():
    parser = argparse.ArgumentParser(
        description="Latih model Random Forest MotoValue AI."
    )
    parser.add_argument(
        "--regenerate-synthetic",
        action="store_true",
        help="Buat ulang dataset sintetis (akan menimpa CSV demo yang ada)."
    )
    args = parser.parse_args()

    df, dataset_status = load_dataset(regenerate=args.regenerate_synthetic)

    if len(df) < 10:
        raise ValueError("Dataset terlalu sedikit. Minimal 10 baris diperlukan.")

    for column in ["tahun", "cc", "kilometer", "harga"]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    X = df[FEATURES]
    y = df[TARGET]

    categorical_features = ["merek", "model", "transmisi"]
    numerical_features = ["tahun", "cc", "kilometer"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                n_estimators=200,
                max_depth=15,
                min_samples_split=2,
                random_state=42,
                n_jobs=-1
            )
        )
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("\nMelatih model Random Forest...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = float(r2_score(y_test, predictions))

    # Feature importance dihitung pada fitur asli melalui permutation importance.
    importance_result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=5,
        random_state=42,
        scoring="r2",
        n_jobs=-1
    )

    importance_values = np.maximum(importance_result.importances_mean, 0)
    total_importance = float(importance_values.sum())

    if total_importance > 0:
        importance_percent = importance_values / total_importance * 100
    else:
        importance_percent = np.zeros(len(FEATURES))

    feature_importance = [
        {
            "fitur": feature,
            "importance": round(float(value), 2)
        }
        for feature, value in zip(FEATURES, importance_percent)
    ]
    feature_importance.sort(
        key=lambda item: item["importance"], reverse=True
    )

    evaluation = {
        "algorithm": "Random Forest Regression",
        "dataset_status": dataset_status,
        "total_data": int(len(df)),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "test_size": 0.2,
        "random_state": 42,
        "n_estimators": 200,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "r2_percent": round(r2 * 100, 2),
        "training_year_range": [
            int(df["tahun"].min()),
            int(df["tahun"].max())
        ],
        "feature_importance": feature_importance,
        "features": FEATURES,
        "target": TARGET,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Evaluasi ini berasal dari dataset sintetis/demo. "
            "Nilai metrik tidak membuktikan akurasi pada harga pasar nyata."
        )
    }

    predictions_df = pd.DataFrame({
        "harga_aktual": y_test.to_numpy(),
        "harga_prediksi": predictions,
        "error_absolut": np.abs(y_test.to_numpy() - predictions)
    })
    predictions_df.to_csv(PREDICTIONS_PATH, index=False)

    joblib.dump(pipeline, MODEL_PATH)

    with EVALUATION_PATH.open("w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUASI MODEL ==========")
    print(f"MAE  : Rp {mae:,.0f}")
    print(f"RMSE : Rp {rmse:,.0f}")
    print(f"R2   : {r2:.4f} ({r2 * 100:.2f}%)")
    print(f"Data : {len(df)}")
    print("\nFeature importance:")
    for item in feature_importance:
        print(f"- {item['fitur']}: {item['importance']:.2f}%")

    print("\nModel berhasil disimpan:", MODEL_PATH)
    print("Evaluasi disimpan:", EVALUATION_PATH)
    print("Prediksi pengujian disimpan:", PREDICTIONS_PATH)
    print("STATUS: MODEL DEMO - DATASET SINTETIS")


if __name__ == "__main__":
    main()
