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
# MOTOVALUE AI - UJI COBA DATASET IKLAN
# File model percobaan disimpan terpisah.
# Model demo lama tidak ditimpa.
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_DATASET = "dataset_motovalue_259_km_estimasi.csv"
FEATURES = ["merek", "model", "tahun", "cc", "kilometer", "transmisi"]
TARGET_SOURCE = "harga_rp"
TARGET_MODEL = "harga"

REQUIRED_COLUMNS = FEATURES + [TARGET_SOURCE]


def load_market_dataset(filename):
    dataset_path = DATA_DIR / filename

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {dataset_path}\n"
            "Pastikan CSV berada di dalam folder dataset."
        )

    df = pd.read_csv(dataset_path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Kolom dataset belum sesuai: " + ", ".join(missing_columns)
        )

    # Pertahankan informasi asal kilometer untuk menghitung jumlah estimasi.
    estimated_km_count = None
    if "status_kilometer" in df.columns:
        estimated_km_count = int(
            df["status_kilometer"].astype(str).str.lower().eq("estimasi").sum()
        )

    # Samakan nama target agar pipeline tetap konsisten.
    df = df[FEATURES + [TARGET_SOURCE]].copy()
    df = df.rename(columns={TARGET_SOURCE: TARGET_MODEL})

    for column in ["tahun", "cc", "kilometer", TARGET_MODEL]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df.isnull().any().any():
        null_counts = df.isnull().sum()
        null_counts = null_counts[null_counts > 0].to_dict()
        raise ValueError(
            "Masih ada nilai kosong/tidak valid pada kolom model: "
            + str(null_counts)
            + ". Periksa dataset sebelum training."
        )

    if len(df) < 10:
        raise ValueError("Dataset terlalu sedikit. Minimal 10 baris diperlukan.")

    if (df[TARGET_MODEL] <= 0).any():
        raise ValueError("Ada harga nol atau negatif. Periksa harga_rp.")

    if (df["kilometer"] < 0).any():
        raise ValueError("Ada kilometer negatif. Periksa kolom kilometer.")

    df["tahun"] = df["tahun"].astype(int)
    df["cc"] = df["cc"].astype(int)
    df["kilometer"] = df["kilometer"].astype(int)
    df[TARGET_MODEL] = df[TARGET_MODEL].astype(float)

    return df, dataset_path, estimated_km_count


def main():
    parser = argparse.ArgumentParser(
        description="Uji coba Random Forest MotoValue dengan dataset iklan."
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET,
        help=f"Nama CSV di folder dataset (default: {DEFAULT_DATASET})"
    )
    args = parser.parse_args()

    df, dataset_path, estimated_km_count = load_market_dataset(args.dataset)

    X = df[FEATURES]
    y = df[TARGET_MODEL]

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

    print("\nMelatih model Random Forest dengan dataset iklan...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = float(r2_score(y_test, predictions))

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

    suffix = "trial_259"
    model_path = MODEL_DIR / f"motovalue_rf_{suffix}.pkl"
    evaluation_path = MODEL_DIR / f"model_evaluation_{suffix}.json"
    predictions_path = MODEL_DIR / f"evaluation_predictions_{suffix}.csv"

    evaluation = {
        "algorithm": "Random Forest Regression",
        "dataset_status": "DATA IKLAN / KANDIDAT - UJI COBA",
        "dataset_file": dataset_path.name,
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
        "estimated_kilometer_rows": estimated_km_count,
        "feature_importance": feature_importance,
        "features": FEATURES,
        "target": TARGET_MODEL,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Uji coba awal menggunakan data iklan kandidat, bukan seluruhnya "
            "data transaksi terverifikasi. Kilometer yang berstatus Estimasi "
            "bukan pembacaan odometer asli. Data perlu diverifikasi dan "
            "dibersihkan sebelum hasil dianggap mewakili harga pasar."
        )
    }

    predictions_df = pd.DataFrame({
        "harga_aktual": y_test.to_numpy(),
        "harga_prediksi": predictions,
        "error_absolut": np.abs(y_test.to_numpy() - predictions)
    })
    predictions_df.to_csv(predictions_path, index=False)

    joblib.dump(pipeline, model_path)

    with evaluation_path.open("w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=4, ensure_ascii=False)

    print("\n========== HASIL UJI COBA ==========")
    print(f"Dataset : {dataset_path.name}")
    print(f"Total   : {len(df)} baris")
    print(f"Training: {len(X_train)} baris")
    print(f"Testing : {len(X_test)} baris")
    if estimated_km_count is not None:
        print(f"KM estimasi: {estimated_km_count} baris")
    print(f"MAE  : Rp {mae:,.0f}")
    print(f"RMSE : Rp {rmse:,.0f}")
    print(f"R2   : {r2:.4f} ({r2 * 100:.2f}%)")

    print("\nFeature importance:")
    for item in feature_importance:
        print(f"- {item['fitur']}: {item['importance']:.2f}%")

    print("\nFile percobaan disimpan terpisah:")
    print("Model     :", model_path)
    print("Evaluasi  :", evaluation_path)
    print("Prediksi  :", predictions_path)
    print("\nCATATAN: Hasil ini masih uji coba data iklan kandidat.")


if __name__ == "__main__":
    main()
