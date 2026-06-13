# Panduan Dashboard Google Looker Studio

Dashboard membaca data dari tabel **`patients_historical`** (299 pasien + risiko terprediksi) di Supabase.
Looker Studio dirakit lewat GUI — ikuti langkah berikut.

## A. Hubungkan Looker ke Supabase (konektor PostgreSQL)

> **Supabase WAJIB SSL.** Tanpa SSL → error koneksi (`d66e278d`); kalau centang "Aktifkan SSL" di form Dasar,
> Looker minta file sertifikat. **Solusi termudah: pakai tab `URL JDBC` dengan `sslmode=require`** —
> SSL aktif TANPA perlu unggah file sertifikat.

1. Buka https://lookerstudio.google.com → **Create → Data source** → konektor **PostgreSQL**.
2. **Ambil DB password** (yang dipakai = password DATABASE, **bukan** anon key):
   Supabase Dashboard → **Project Settings → Database → Reset database password** → salin password baru.
3. Pilih tab **URL JDBC**, isi:

   | Field | Nilai |
   |-------|-------|
   | URL JDBC | `jdbc:postgresql://aws-1-ap-southeast-1.pooler.supabase.com:5432/postgres?sslmode=require` |
   | Nama pengguna | `postgres.srqfkdrqumceqystfrnk` |
   | Sandi | *(DB password dari langkah 2)* |

   > **PENTING:** host pooler project ini = **`aws-1-ap-southeast-1`** (BUKAN `aws-0` — itu memberi error
   > "tenant not found"). Port **5432** (session). Akhiran `?sslmode=require` = terenkripsi tanpa verifikasi
   > sertifikat → tak perlu file `.crt`.

4. **Authenticate** → pilih tabel **`patients_historical`** → **Connect** → **Create Report**.

### Kalau tetap mau pakai form Dasar + SSL (perlu sertifikat)
1. Supabase Dashboard → **Settings → Database → SSL Configuration → Download certificate** (file `prod-ca-*.crt`).
2. Di form Dasar: isi Host/Port/Database/Username/Password, centang **Aktifkan SSL**, unggah file `.crt` itu di
   kolom **Server's CA certificate**. Biarkan Client certificate & Client key **kosong**.

### Alternatif LIVE tanpa PostgreSQL (REST)
Tabel `patients_historical` sudah **read-publik**, jadi bisa dibaca live via REST:
`GET {SUPABASE_URL}/rest/v1/patients_historical?select=*` dengan header `apikey: <anon key>`.
Pakai **community connector JSON/REST** di Looker bila konektor PostgreSQL terus bermasalah — tetap terhubung ke Supabase.

> **Catatan soal Google Sheets:** data historis 299 pasien ini **statis** (tak berubah), jadi mengimpor
> `data/looker_heart_failure.csv` ke Sheets = data yang SAMA persis dengan di Supabase — tetap sah sebagai
> dashboard project Anda. Bedanya hanya: Sheets tidak menampilkan `predictions_log` yang bertambah live.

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
