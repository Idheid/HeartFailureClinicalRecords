"""Logging prediksi ke Supabase (Postgres) lewat REST PostgREST.

Memakai urllib agar tidak menambah dependency. Bersifat best-effort:
kegagalan logging tidak boleh menggagalkan prediksi untuk pengguna.
"""
import json
import os
import urllib.request

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")  # publishable / anon key
TABLE = os.environ.get("SUPABASE_TABLE", "predictions_log")


def is_configured():
    return bool(SUPABASE_URL and SUPABASE_KEY)


def log_prediction(inputs, result):
    """Simpan satu baris prediksi. Return True bila sukses, False bila dilewati/gagal."""
    if not is_configured():
        return False
    try:
        # Kirim int untuk nilai bulat (kolom integer/smallint menolak 18.0), float untuk desimal.
        def _num(v):
            f = float(v)
            return int(f) if f.is_integer() else f

        payload = {k: _num(v) for k, v in inputs.items()}
        payload["risk_proba"] = round(float(result["proba"]), 4)
        payload["risk_pred"] = int(result["label"])

        req = urllib.request.Request(
            f"{SUPABASE_URL}/rest/v1/{TABLE}",
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "apikey": SUPABASE_KEY,
                "Authorization": f"Bearer {SUPABASE_KEY}",
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status in (200, 201, 204)
    except Exception:
        return False
