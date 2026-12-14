from pathlib import Path
from datetime import datetime
import json
import sqlite3
from contextlib import closing

import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

# ==========================================
# MOTOVALUE AI - FLASK BACKEND
# Upgrade: SQLite history + analytics + evaluation API
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "motovalue_rf.pkl"
TRIAL_MODEL_PATH = BASE_DIR / "models" / "motovalue_rf_trial_259.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "motor_demo_sintetis.csv"
EVALUATION_PATH = BASE_DIR / "models" / "model_evaluation.json"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH = DATABASE_DIR / "motovalue.db"

app = Flask(__name__)

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        "Model belum ditemukan. Jalankan python train_model.py terlebih dahulu."
    )

model = joblib.load(MODEL_PATH)

trial_model = (
    joblib.load(TRIAL_MODEL_PATH)
    if TRIAL_MODEL_PATH.exists()
    else None
)

MOTOR_OPTIONS = {
    "Honda": {
        "BeAT": 110,
        "Vario 125": 125,
        "Vario 160": 160,
        "Scoopy": 110
    },
    "Yamaha": {
        "Mio M3": 125,
        "NMAX": 155,
        "Aerox": 155
    }
}


def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with closing(get_db_connection()) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                waktu TEXT NOT NULL,
                merek TEXT NOT NULL,
                model TEXT NOT NULL,
                tahun INTEGER NOT NULL,
                cc INTEGER NOT NULL,
                kilometer INTEGER NOT NULL,
                transmisi TEXT NOT NULL,
                harga_estimasi INTEGER NOT NULL,
                rentang_bawah INTEGER NOT NULL,
                rentang_atas INTEGER NOT NULL,
                status_data TEXT NOT NULL
            )
        """)
        connection.commit()


initialize_database()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/options", methods=["GET"])
def get_options():
    return jsonify(MOTOR_OPTIONS)


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True) or {}

        merek = str(data.get("merek", "")).strip()
        model_motor = str(data.get("model", "")).strip()
        tahun = int(data.get("tahun", 0))
        kilometer = int(data.get("kilometer", -1))
        transmisi = str(data.get("transmisi", "")).strip()

        if merek not in MOTOR_OPTIONS:
            return jsonify({
                "success": False,
                "message": "Merek motor tidak tersedia."
            }), 400

        if model_motor not in MOTOR_OPTIONS[merek]:
            return jsonify({
                "success": False,
                "message": "Model motor tidak sesuai dengan merek."
            }), 400

        cc = MOTOR_OPTIONS[merek][model_motor]

        if not 2010 <= tahun <= datetime.now().year:
            return jsonify({
                "success": False,
                "message": "Tahun kendaraan tidak valid."
            }), 400

        if not 0 <= kilometer <= 300000:
            return jsonify({
                "success": False,
                "message": "Kilometer kendaraan harus antara 0 dan 300.000."
            }), 400

        if transmisi != "CVT":
            return jsonify({
                "success": False,
                "message": "Transmisi tidak didukung."
            }), 400

        input_data = pd.DataFrame([{
            "merek": merek,
            "model": model_motor,
            "tahun": tahun,
            "cc": cc,
            "kilometer": kilometer,
            "transmisi": transmisi
        }])

        predicted_price = float(model.predict(input_data)[0])
        predicted_price = max(0, predicted_price)
        predicted_price = int(round(predicted_price / 10000) * 10000)

        lower_price = int(predicted_price * 0.95)
        upper_price = int(predicted_price * 1.05)

        evaluation = load_evaluation()
        year_range = evaluation.get("training_year_range", [])
        warning = None
        if len(year_range) == 2 and not (year_range[0] <= tahun <= year_range[1]):
            warning = (
                f"Tahun {tahun} berada di luar rentang tahun data latih "
                f"({year_range[0]}–{year_range[1]}). Hasil perlu ditafsirkan hati-hati."
            )

        waktu = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        status_data = evaluation.get("dataset_status", "SINTETIS / DEMO")

        with closing(get_db_connection()) as connection:
            cursor = connection.execute("""
                INSERT INTO prediction_history (
                    waktu, merek, model, tahun, cc, kilometer, transmisi,
                    harga_estimasi, rentang_bawah, rentang_atas, status_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                waktu, merek, model_motor, tahun, cc, kilometer, transmisi,
                predicted_price, lower_price, upper_price, status_data
            ))
            prediction_id = cursor.lastrowid
            connection.commit()

        return jsonify({
            "success": True,
            "id": prediction_id,
            "waktu": waktu,
            "merek": merek,
            "model": model_motor,
            "tahun": tahun,
            "cc": cc,
            "kilometer": kilometer,
            "transmisi": transmisi,
            "harga_estimasi": predicted_price,
            "rentang_bawah": lower_price,
            "rentang_atas": upper_price,
            "status_data": status_data,
            "peringatan_model": warning
        })

    except (ValueError, TypeError):
        return jsonify({
            "success": False,
            "message": "Periksa kembali data kendaraan yang dimasukkan."
        }), 400

    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({
            "success": False,
            "message": "Terjadi kesalahan saat melakukan estimasi."
        }), 500


@app.route("/api/compare-predict", methods=["POST"])
def compare_predict():
    try:
        if trial_model is None:
            return jsonify({
                "success": False,
                "message": "Model trial belum ditemukan."
            }), 503

        data = request.get_json(silent=True) or {}

        merek = str(data.get("merek", "")).strip()
        model_motor = str(data.get("model", "")).strip()
        tahun = int(data.get("tahun", 0))
        kilometer = int(data.get("kilometer", -1))
        transmisi = str(data.get("transmisi", "")).strip()

        if merek not in MOTOR_OPTIONS:
            return jsonify({
                "success": False,
                "message": "Merek motor tidak tersedia."
            }), 400

        if model_motor not in MOTOR_OPTIONS[merek]:
            return jsonify({
                "success": False,
                "message": "Model motor tidak sesuai dengan merek."
            }), 400

        if not 2010 <= tahun <= datetime.now().year:
            return jsonify({
                "success": False,
                "message": "Tahun kendaraan tidak valid."
            }), 400

        if not 0 <= kilometer <= 300000:
            return jsonify({
                "success": False,
                "message": "Kilometer harus antara 0 dan 300.000."
            }), 400

        if transmisi != "CVT":
            return jsonify({
                "success": False,
                "message": "Transmisi tidak didukung."
            }), 400

        input_data = pd.DataFrame([{
            "merek": merek,
            "model": model_motor,
            "tahun": tahun,
            "cc": MOTOR_OPTIONS[merek][model_motor],
            "kilometer": kilometer,
            "transmisi": transmisi
        }])

        old_price = max(0, float(model.predict(input_data)[0]))
        trial_price = max(0, float(trial_model.predict(input_data)[0]))

        old_price = int(round(old_price / 10000) * 10000)
        trial_price = int(round(trial_price / 10000) * 10000)

        return jsonify({
            "success": True,
            "input": {
                "merek": merek,
                "model": model_motor,
                "tahun": tahun,
                "cc": MOTOR_OPTIONS[merek][model_motor],
                "kilometer": kilometer,
                "transmisi": transmisi
            },
            "model_sintetis": {
                "harga_estimasi": old_price,
                "status": "SINTETIS / DEMO"
            },
            "model_dataset_iklan_trial": {
                "harga_estimasi": trial_price,
                "status": "DATA IKLAN KANDIDAT / UJI COBA"
            },
            "selisih": abs(trial_price - old_price),
            "catatan": (
                "Perbandingan keluaran dua model, bukan bukti model "
                "yang lebih akurat. Model trial menggunakan data "
                "iklan kandidat yang masih perlu diverifikasi."
            )
        })

    except (ValueError, TypeError):
        return jsonify({
            "success": False,
            "message": "Periksa kembali data kendaraan."
        }), 400

    except Exception:
        app.logger.exception("Model comparison failed")
        return jsonify({
            "success": False,
            "message": "Terjadi kesalahan saat membandingkan model."
        }), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    with closing(get_db_connection()) as connection:
        rows = connection.execute("""
            SELECT id, waktu, merek, model, tahun, cc, kilometer,
                   transmisi, harga_estimasi, rentang_bawah,
                   rentang_atas, status_data
            FROM prediction_history
            ORDER BY id DESC
            LIMIT 100
        """).fetchall()

    return jsonify({
        "success": True,
        "history": [dict(row) for row in rows]
    })


def load_evaluation():
    if not EVALUATION_PATH.exists():
        return {}
    try:
        with EVALUATION_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        app.logger.exception("Could not read model evaluation metadata")
        return {}


@app.route("/api/evaluation", methods=["GET"])
def get_evaluation():
    evaluation = load_evaluation()
    if not evaluation:
        return jsonify({
            "success": False,
            "message": "Informasi evaluasi belum tersedia. Jalankan train_model.py."
        }), 404

    return jsonify({
        "success": True,
        "evaluation": evaluation
    })


@app.route("/api/analytics", methods=["GET"])
def get_analytics():
    if not DATASET_PATH.exists():
        return jsonify({
            "success": False,
            "message": "Dataset tidak ditemukan."
        }), 404

    try:
        df = pd.read_csv(DATASET_PATH)
        required = {"merek", "model", "tahun", "harga"}
        if not required.issubset(df.columns):
            return jsonify({
                "success": False,
                "message": "Kolom dataset tidak lengkap untuk analitik."
            }), 500

        brand_summary = (
            df.groupby("merek")["harga"]
            .agg(["count", "mean"])
            .reset_index()
        )
        year_summary = (
            df.groupby("tahun")["harga"]
            .mean()
            .reset_index()
            .sort_values("tahun")
        )
        model_summary = (
            df.groupby("model")["harga"]
            .agg(["count", "mean"])
            .reset_index()
            .sort_values("count", ascending=False)
        )

        return jsonify({
            "success": True,
            "dataset_status": load_evaluation().get(
                "dataset_status", "STATUS BELUM DITETAPKAN"
            ),
            "total_data": int(len(df)),
            "rata_rata_harga": float(df["harga"].mean()),
            "brand_summary": [
                {
                    "merek": row["merek"],
                    "jumlah": int(row["count"]),
                    "rata_rata_harga": float(row["mean"])
                }
                for _, row in brand_summary.iterrows()
            ],
            "year_summary": [
                {
                    "tahun": int(row["tahun"]),
                    "rata_rata_harga": float(row["harga"])
                }
                for _, row in year_summary.iterrows()
            ],
            "model_summary": [
                {
                    "model": row["model"],
                    "jumlah": int(row["count"]),
                    "rata_rata_harga": float(row["mean"])
                }
                for _, row in model_summary.iterrows()
            ]
        })

    except Exception:
        app.logger.exception("Analytics failed")
        return jsonify({
            "success": False,
            "message": "Gagal memproses analisis dataset."
        }), 500
    

@app.route("/api/evaluation-points", methods=["GET"])
def evaluation_points():
    try:
        file_path = Path(__file__).resolve().parent / "models" / "evaluation_predictions.csv"

        if not file_path.exists():
            return jsonify({
                "success": False,
                "message": "File evaluasi prediksi tidak ditemukan."
            }), 404

        df = pd.read_csv(file_path)

        required_columns = ["harga_aktual", "harga_prediksi"]

        if not all(col in df.columns for col in required_columns):
            return jsonify({
                "success": False,
                "message": "Kolom CSV tidak sesuai."
            }), 400

        df = df[required_columns].apply(pd.to_numeric, errors="coerce")
        df = df.dropna()

        if df.empty:
            return jsonify({
                "success": False,
                "message": "Data evaluasi kosong."
            }), 400

        points = [
            {
                "aktual": float(row["harga_aktual"]),
                "prediksi": float(row["harga_prediksi"])
            }
            for _, row in df.iterrows()
        ]

        nilai_min = float(
            min(df["harga_aktual"].min(), df["harga_prediksi"].min())
        )
        nilai_max = float(
            max(df["harga_aktual"].max(), df["harga_prediksi"].max())
        )

        return jsonify({
            "success": True,
            "points": points,
            "reference_line": [
                {"x": nilai_min, "y": nilai_min},
                {"x": nilai_max, "y": nilai_max}
            ]
        })

    except Exception as error:
        return jsonify({
            "success": False,
            "message": str(error)
        }), 500
    

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
