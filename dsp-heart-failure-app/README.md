---
title: HF Risk Predictor
emoji: 🫀
colorFrom: red
colorTo: pink
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Heart Failure Risk Predictor

Web app pendukung keputusan klinis untuk **memprediksi risiko mortalitas pasien gagal jantung**
dan **memvisualisasikan faktor-faktor pendorongnya**.

Data Science Project — Ilmu Komputer, FMIPA, Universitas Lampung.
Dataset: Heart Failure Clinical Records (UCI, Chicco & Jurman 2020).

## Fitur
- **Dashboard** — visualisasi faktor mortalitas via Google Looker Studio (embed).
- **Prediksi** — input 11 parameter klinis → label Selamat/Meninggal + probabilitas + penjelasan faktor.

## Model
Logistic Regression (`class_weight='balanced'`) tanpa fitur `time` (menghindari *leakage*),
dengan *decision threshold* disetel untuk recall tinggi. Diekspor dari notebook ke `artifacts/`.

## Environment variables (Settings → Variables and secrets)
| Variable | Wajib | Keterangan |
|----------|-------|------------|
| `SUPABASE_URL` | opsional | URL project Supabase (untuk logging prediksi) |
| `SUPABASE_KEY` | opsional | Publishable/anon key Supabase |
| `SUPABASE_TABLE` | opsional | Default `predictions_log` |
| `LOOKER_EMBED_URL` | opsional | URL embed report Google Looker Studio |

Tanpa variable Supabase, prediksi tetap berjalan (logging dilewati). Tanpa `LOOKER_EMBED_URL`,
halaman Dashboard menampilkan petunjuk konfigurasi.

## Menjalankan lokal
```bash
pip install -r requirements.txt
python app.py          # http://localhost:7860
```

> ⚠️ Alat bantu akademik — bukan pengganti penilaian klinis profesional.
