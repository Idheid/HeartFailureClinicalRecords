"""Web app Heart Failure: Dashboard (Looker) + Prediksi mortalitas.

Data Science Project - Ilmu Komputer, FMIPA, Universitas Lampung.
"""
import os

from flask import Flask, render_template, request

import db
import model_util

app = Flask(__name__)

# URL embed report Google Looker Studio (di-set lewat environment variable).
LOOKER_EMBED_URL = os.environ.get("LOOKER_EMBED_URL", "")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", looker_url=LOOKER_EMBED_URL)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    specs = model_util.get_feature_specs()

    if request.method == "POST":
        try:
            inputs = {}
            for s in specs:
                raw = request.form.get(s["name"], "").strip()
                if raw == "":
                    raise ValueError(f"Field '{s['label']}' wajib diisi.")
                val = float(raw)
                # Validasi rentang klinis untuk fitur kontinu
                if s["type"] == "continuous":
                    lo, hi = s["min"], s["max"]
                    # Toleransi sedikit di luar rentang data (faktor 1.5x), tetapi tolak nilai mustahil
                    if val < 0 or val > hi * 3:
                        raise ValueError(
                            f"Nilai '{s['label']}' = {val} di luar batas wajar "
                            f"(rentang data {lo}-{hi})."
                        )
                inputs[s["name"]] = val

            result = model_util.predict(inputs)
            logged = db.log_prediction(inputs, result)
            return render_template(
                "predict.html", specs=specs, result=result, inputs=inputs, logged=logged
            )
        except ValueError as e:
            return render_template(
                "predict.html", specs=specs, error=str(e), inputs=request.form.to_dict()
            )
        except Exception:
            return render_template(
                "predict.html",
                specs=specs,
                error="Terjadi kesalahan saat memproses prediksi. Periksa kembali input Anda.",
                inputs=request.form.to_dict(),
            )

    return render_template("predict.html", specs=specs)


@app.route("/health")
def health():
    return {"status": "ok", "model_loaded": model_util.load_model()[0] is not None}


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
