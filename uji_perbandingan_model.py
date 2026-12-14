from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_LAMA = MODEL_DIR / "motovalue_rf.pkl"
MODEL_TRIAL = MODEL_DIR / "motovalue_rf_trial_259.pkl"

FEATURES = ["merek", "model", "tahun", "cc", "kilometer", "transmisi"]

# Contoh input uji. Ini hanya membandingkan keluaran dua model,
# bukan mengukur akurasi harga pasar.
TEST_CASES = [
    {
        "nama_uji": "Yamaha NMAX 2021",
        "merek": "Yamaha",
        "model": "NMAX",
        "tahun": 2021,
        "cc": 155,
        "kilometer": 13000,
        "transmisi": "CVT",
    },
    {
        "nama_uji": "Honda BeAT 2022",
        "merek": "Honda",
        "model": "BeAT",
        "tahun": 2022,
        "cc": 110,
        "kilometer": 18000,
        "transmisi": "CVT",
    },
    {
        "nama_uji": "Yamaha Aerox 2023",
        "merek": "Yamaha",
        "model": "Aerox",
        "tahun": 2023,
        "cc": 155,
        "kilometer": 12000,
        "transmisi": "CVT",
    },
]


def rupiah(value):
    return f"Rp{value:,.0f}".replace(",", ".")


def main():
    for path in [MODEL_LAMA, MODEL_TRIAL]:
        if not path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {path}\n"
                "Pastikan model lama dan model trial ada di folder models."
            )

    model_lama = joblib.load(MODEL_LAMA)
    model_trial = joblib.load(MODEL_TRIAL)

    print("\n========== PERBANDINGAN PREDIKSI MODEL ==========")
    print("Catatan: ini uji keluaran pada contoh input, bukan validasi akurasi.\n")

    rows = []
    for case in TEST_CASES:
        X = pd.DataFrame(
            [{column: case[column] for column in FEATURES}],
            columns=FEATURES
        )

        pred_lama = float(model_lama.predict(X)[0])
        pred_trial = float(model_trial.predict(X)[0])

        rows.append({
            "Motor": case["nama_uji"],
            "Model sintetis": rupiah(pred_lama),
            "Model dataset iklan": rupiah(pred_trial),
            "Selisih": rupiah(abs(pred_trial - pred_lama)),
        })

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))

    output = BASE_DIR / "hasil_perbandingan_model.csv"
    result.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"\nHasil disimpan di: {output}")


if __name__ == "__main__":
    main()
