# Panduan Dashboard Google Looker Studio

Dashboard membaca data dari tabel **`patients_historical`** (299 pasien + risiko terprediksi) di Supabase.
Looker Studio dirakit lewat GUI — ikuti langkah berikut.

## A. Hubungkan Looker ke Supabase (konektor PostgreSQL)

1. Buka https://lookerstudio.google.com → **Create → Data source**.
2. Pilih konektor **PostgreSQL**.
3. Isi koneksi (ambil nilai pasti dari **Supabase Dashboard → Project Settings → Database → Connection pooling / Session pooler**):

   | Field | Nilai |
   |-------|-------|
   | Host | `aws-0-ap-southeast-1.pooler.supabase.com` |
   | Port | `5432` |
   | Database | `postgres` |
   | Username | `postgres.srqfkdrqumceqystfrnk` |
   | Password | *(DB password project — lihat/reset di Supabase → Settings → Database)* |
   | Enable SSL | ✓ centang |

4. **Authenticate** → pilih tabel **`patients_historical`** → **Connect** → **Create Report**.

> **Alternatif lebih mudah (tanpa DB password):** karena ini dataset publik, Anda bisa impor file
> `data/looker_heart_failure.csv` ke **Google Sheets**, lalu di Looker pilih konektor **Google Sheets**.
> Hasil dashboard sama; hanya logging prediksi yang tetap di Supabase.

## B. Rancang visualisasi (saran)

Fokus: **faktor yang memengaruhi mortalitas**. Field penting: `death_event` (0/1), `risk_category`,
`risk_proba`, `ejection_fraction`, `serum_creatinine`, `age`, `serum_sodium`.

1. **Scorecard** ×3 — Total pasien (`Record Count`), Total meninggal (`SUM death_event`),
   Mortality rate (`AVG death_event` → format %).
2. **Bar chart** — Dimensi `risk_category`, Metrik `AVG death_event` (% kematian per kategori risiko).
3. **Scatter** — X `ejection_fraction`, Y `serum_creatinine`, warna `death_event`
   (memperlihatkan klaster pasien berisiko: EF rendah + kreatinin tinggi).
4. **Column** — `AVG ejection_fraction` dan `AVG serum_creatinine` dikelompokkan `death_event`.
5. **Histogram/Bar** — distribusi `age` per `death_event`.
6. (Opsional) **Table** — daftar pasien `risk_category = 'Sangat Tinggi'`.

Beri judul report, mis. **"Analisis Mortalitas Gagal Jantung"**.

## C. Embed ke web app

1. Di Looker: **Share → Manage access** → set **Anyone with the link can view**.
2. **Share → Embed report** → centang **Enable embedding** → salin **Embed URL**.
3. Di Hugging Face Space → **Settings → Variables** → set `LOOKER_EMBED_URL` = URL embed tadi.
4. Muat ulang halaman **/dashboard** pada app — report akan tampil.

> Catatan: tabel `patients_historical` sudah diberi policy **read publik** sehingga aman dibaca Looker.
> Tabel `predictions_log` TIDAK dibuka untuk read publik (privasi log pemakaian).
