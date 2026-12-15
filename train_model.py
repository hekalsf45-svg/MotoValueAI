from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# ==========================================================
# MOTOVALUE AI - TRAINING MODEL FINAL
# Sumber: dataset/motovalue_dataset_final_499.csv
# Model menggunakan 6 fitur, termasuk kilometer.
# Catatan: sebagian kilometer merupakan estimasi, bukan odometer asli.
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "motovalue_dataset_final_499.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "motovalue_rf.pkl"
EVALUATION_PATH = MODEL_DIR / "model_evaluation.json"
PREDICTIONS_PATH = MODEL_DIR / "evaluation_predictions.csv"

FEATURES = ["merek", "model", "tahun", "cc", "kilometer", "transmisi"]
TARGET = "harga_rp"
REQUIRED_COLUMNS = FEATURES + [TARGET]


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset final tidak ditemukan: {DATASET_PATH}\n"
            "Pastikan file motovalue_dataset_final_499.csv berada di folder dataset."
        )

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Kolom wajib tidak ditemukan: " + ", ".join(missing_columns)
        )

    # Pastikan kolom numerik benar-benar numerik.
    for col in ["tahun", "cc", "kilometer", TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Buang hanya baris yang tidak memiliki fitur/target wajib.
    before = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    removed = before - len(df)

    if len(df) < 30:
        raise ValueError(
            f"Data valid hanya {len(df)} baris. Minimal 30 baris untuk training awal."
        )

    if (df[TARGET] <= 0).any():
        raise ValueError("Terdapat harga <= 0. Periksa dataset sebelum training.")

    if (df["kilometer"] < 0).any():
        raise ValueError("Terdapat kilometer negatif. Periksa dataset.")

    # Rapikan tipe dan teks.
    for col in ["merek", "model", "transmisi"]:
        df[col] = df[col].astype(str).str.strip()

    df["tahun"] = df["tahun"].astype(int)
    df["cc"] = df["cc"].astype(int)
    df["kilometer"] = df["kilometer"].astype(int)
    df[TARGET] = df[TARGET].astype(float)

    X = df[FEATURES]
    y = df[TARGET]

    categorical_features = ["merek", "model", "transmisi"]
    numerical_features = ["tahun", "cc", "kilometer"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("numerical", "passthrough", numerical_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=300,
                    max_depth=15,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print("Melatih Random Forest dengan dataset final...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, predictions))
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    r2 = float(r2_score(y_test, predictions))

    importance_result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2",
        n_jobs=-1,
    )

    importance_values = np.maximum(importance_result.importances_mean, 0)
    total_importance = float(importance_values.sum())
    if total_importance > 0:
        importance_percent = importance_values / total_importance * 100
    else:
        importance_percent = np.zeros(len(FEATURES))

    feature_importance = [
        {"fitur": feature, "importance": round(float(value), 2)}
        for feature, value in zip(FEATURES, importance_percent)
    ]
    feature_importance.sort(key=lambda item: item["importance"], reverse=True)

    # Ringkasan asal kilometer untuk transparansi metodologi.
    km_original = 0
    km_estimated = 0
    if "status_kilometer" in df.columns:
        status = df["status_kilometer"].astype(str).str.lower()
        km_original = int(status.str.contains("asli dari data", regex=False).sum())
        km_estimated = int(status.str.contains("estimasi", regex=False).sum())

    evaluation = {
        "algorithm": "Random Forest Regression",
        "dataset_status": "DATASET FINAL MOTOVALUE - DATA IKLAN KANDIDAT",
        "dataset_file": "dataset/motovalue_dataset_final_499.csv",
        "total_data": int(len(df)),
        "rows_removed_missing_required": int(removed),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "test_size": 0.20,
        "random_state": 42,
        "n_estimators": 300,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "r2_percent": round(r2 * 100, 2),
        "training_year_range": [int(df["tahun"].min()), int(df["tahun"].max())],
        "feature_importance": feature_importance,
        "features": FEATURES,
        "target": TARGET,
        "kilometer_original_rows": km_original,
        "kilometer_estimated_rows": km_estimated,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "note": (
            "Model dilatih menggunakan dataset kandidat iklan MotoValue. "
            "Sebagian nilai kilometer merupakan estimasi/imputasi dan bukan "
            "odometer asli yang terverifikasi. Data iklan bukan bukti transaksi "
            "jual-beli; metrik evaluasi pada split acak ini tidak boleh dianggap "
            "sebagai jaminan akurasi harga pasar."
        ),
    }

    pd.DataFrame(
        {
            "harga_aktual": y_test.to_numpy(),
            "harga_prediksi": predictions,
            "error_absolut": np.abs(y_test.to_numpy() - predictions),
        }
    ).to_csv(PREDICTIONS_PATH, index=False)

    joblib.dump(pipeline, MODEL_PATH)
    with EVALUATION_PATH.open("w", encoding="utf-8") as file:
        json.dump(evaluation, file, indent=4, ensure_ascii=False)

    print("\n========== EVALUASI MODEL FINAL ==========")
    print(f"Dataset       : {DATASET_PATH.name}")
    print(f"Jumlah data   : {len(df)}")
    print(f"Data latih    : {len(X_train)}")
    print(f"Data uji      : {len(X_test)}")
    print(f"Kilometer asli: {km_original}")
    print(f"Kilometer estimasi: {km_estimated}")
    print(f"MAE           : Rp {mae:,.0f}")
    print(f"RMSE          : Rp {rmse:,.0f}")
    print(f"R2            : {r2:.4f} ({r2 * 100:.2f}%)")
    print("\nFeature importance:")
    for item in feature_importance:
        print(f"- {item['fitur']}: {item['importance']:.2f}%")

    print(f"\nModel disimpan: {MODEL_PATH}")
    print(f"Evaluasi disimpan: {EVALUATION_PATH}")
    print(f"Prediksi uji disimpan: {PREDICTIONS_PATH}")
    print("\nPERHATIAN: Kilometer estimasi tetap ditandai sebagai estimasi.")


if __name__ == "__main__":
    main()
