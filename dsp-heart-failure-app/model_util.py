"""Pemuatan model & logika prediksi untuk web app Heart Failure.

Model final = pipeline scikit-learn/imbalanced-learn (preprocessor + scaler + Logistic Regression)
yang diekspor dari notebook ke artifacts/final_model.joblib.
"""
import json
import os

import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")
DATA_DIR = os.path.join(BASE_DIR, "data")

# Urutan kolom HARUS sama persis dengan saat training (X = drop time & DEATH_EVENT).
FEATURE_ORDER = [
    "age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction",
    "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium",
    "sex", "smoking",
]

_model = None
_meta = None
_specs = None


def load_model():
    """Muat model, metadata, dan spesifikasi fitur sekali (cache di memori)."""
    global _model, _meta, _specs
    if _model is None:
        _model = joblib.load(os.path.join(ARTIFACT_DIR, "final_model.joblib"))
        with open(os.path.join(ARTIFACT_DIR, "model_metadata.json"), encoding="utf-8") as f:
            _meta = json.load(f)
        with open(os.path.join(DATA_DIR, "feature_specs.json"), encoding="utf-8") as f:
            _specs = json.load(f)
    return _model, _meta, _specs


def get_feature_specs():
    """Daftar spesifikasi fitur untuk membangun form (label, satuan, rentang, opsi)."""
    return load_model()[2]["features"]


def get_threshold():
    return float(load_model()[1]["decision_threshold"])


def predict(input_dict):
    """Prediksi dari dict {fitur: nilai}. Mengembalikan label, probabilitas, dan kontribusi faktor."""
    model, meta, specs = load_model()
    thr = float(meta["decision_threshold"])

    row = {f: float(input_dict[f]) for f in FEATURE_ORDER}
    X = pd.DataFrame([row], columns=FEATURE_ORDER)

    proba = float(model.predict_proba(X)[0, 1])
    label = int(proba >= thr)

    return {
        "proba": proba,
        "proba_pct": round(proba * 100, 1),
        "label": label,
        "label_text": "Berisiko Tinggi (Meninggal)" if label else "Risiko Rendah (Cenderung Selamat)",
        "threshold": thr,
        "threshold_pct": round(thr * 100, 1),
        "contributions": _explain(model, X, specs),
    }


def _explain(model, X, specs):
    """Kontribusi tiap fitur ke log-odds risiko = koefisien * nilai_tertransformasi.

    Karena model final linear (Logistic Regression) di atas fitur terstandardisasi,
    kontribusi ini eksak dan mudah ditafsirkan secara klinis.
    """
    try:
        prep = model.named_steps["prep"]
        clf = model.named_steps["clf"]
        names = list(prep.get_feature_names_out())
        Xt = np.asarray(prep.transform(X))[0]
        coef = clf.coef_[0]
        contrib = coef * Xt

        label_map = {s["name"]: s["label"] for s in specs["features"]}
        items = sorted(zip(names, contrib), key=lambda kv: abs(kv[1]), reverse=True)
        return [
            {
                "feature": name,
                "label": label_map.get(name, name),
                "effect": float(c),
                "direction": "naik" if c > 0 else "turun",
            }
            for name, c in items
        ]
    except Exception:
        return []
