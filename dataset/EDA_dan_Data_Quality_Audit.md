# Laporan EDA & Data Quality Audit
## Heart Failure Clinical Records Dataset

**Tanggal:** 12 Juni 2026
**Sumber:** `heart_failure_clinical_records_dataset.csv`
**Grain:** 1 baris = 1 pasien gagal jantung (1 episode follow-up)

---

## 1. Struktur Dataset

- **Dimensi:** 299 baris × 13 kolom
- **Memori:** ~30 KB
- **Target:** `DEATH_EVENT` (0 = selamat, 1 = meninggal selama masa follow-up)

| Tipe | Kolom |
|------|-------|
| Biner (0/1) | anaemia, diabetes, high_blood_pressure, sex, smoking, DEATH_EVENT |
| Kontinu | age, creatinine_phosphokinase, ejection_fraction, platelets, serum_creatinine, serum_sodium, time |

---

## 2. Data Quality Scorecard (jujur)

| Dimensi | Hasil | Status |
|---------|-------|--------|
| **Completeness** (missing value) | 0 dari 3.887 sel kosong (0%) | ✅ Sempurna |
| **Uniqueness** (duplikat) | 0 baris duplikat | ✅ Sempurna |
| **Validity** (rentang & tipe nilai) | Semua nilai biner benar 0/1; rentang klinis masuk akal | ✅ Baik |
| **Consistency** | Tipe data konsisten | ⚠️ 2 catatan kecil (lihat di bawah) |
| **Accuracy** | Tidak ada nilai mustahil (mis. EF 0% atau negatif) | ✅ Baik |
| **Timeliness/Freshness** | Dataset statis/historis, bukan data live | ➖ Tidak relevan |

**Kesimpulan kebersihan: dataset ini SANGAT BERSIH.** Tidak ada missing value, tidak ada duplikat, tidak ada nilai mustahil. Ini memang dataset publik UCI yang sudah dikurasi, bukan rekam medis mentah rumah sakit. Jujur saja: pekerjaan "data cleaning" di sini akan minim — tidak ada yang perlu di-impute atau dibuang.

---

## 3. Catatan Kecil (bukan masalah serius)

1. **`age` punya 2 nilai desimal** (60.667). Kolom usia idealnya integer. Bisa dibulatkan ke 61. Dampak: nyaris nol.
2. **`platelets` punya 25 nilai desimal** (mis. 263358.03). Trombosit biasanya bilangan bulat. Kemungkinan hasil rata-rata pengukuran. Boleh dibulatkan.
3. **Outlier kontinu (lewat IQR):** creatinine_phosphokinase 29 (9,7%), serum_creatinine 29 (9,7%), platelets 21 (7%), serum_sodium 4. **Ini BUKAN error data — ini sinyal klinis nyata.** CPK bisa melonjak ekstrem (sampai 7.861) saat ada kerusakan otot/jantung; serum kreatinin tinggi (sampai 9,4) menandakan gagal ginjal. Jangan dibuang; lakukan transformasi (mis. log) bila perlu untuk modeling.

---

## 4. Class Imbalance (penting untuk modeling)

- Selamat (0): **203 pasien (67,9%)**
- Meninggal (1): **96 pasien (32,1%)**

Imbalance **sedang (~2:1)**, bukan ekstrem. Tetap perlu ditangani karena kasus medis darurat memprioritaskan **Recall/Sensitivitas** (jangan sampai pasien berisiko tinggi diklasifikasikan "aman"). Rekomendasi: gunakan `class_weight='balanced'`, atau SMOTE, dan evaluasi pakai Recall + F1 + ROC-AUC — **bukan** akurasi (akurasi 68% bisa dicapai cuma dengan menebak "semua selamat").

---

## 5. ⚠️ TEMUAN PALING PENTING — Kebocoran Data (`time`)

Ini hal paling jujur dan paling krusial yang harus kamu tahu:

- Korelasi terhadap `DEATH_EVENT`:
  - **`time` = −0,53** (PALING KUAT, jauh di atas yang lain)
  - serum_creatinine = +0,29
  - ejection_fraction = −0,27
  - age = +0,25
  - serum_sodium = −0,20
- Rata-rata `time` pasien selamat = **158 hari**, pasien meninggal = **71 hari**.

**`time` adalah lama periode follow-up (hari), BUKAN data yang tersedia saat dokter mendiagnosis pasien.** Pasien yang meninggal otomatis punya `time` pendek karena pengamatan berhenti saat dia meninggal. Ini adalah **target leakage**: variabel yang nilainya baru diketahui *setelah* outcome terjadi.

Kalau `time` dimasukkan ke model prediksi (web app pendukung keputusan), akurasi akan terlihat tinggi (~85%+) **tetapi modelnya menipu** — di dunia nyata dokter tidak punya `time` saat memeriksa pasien baru. Model jadi tidak berguna secara klinis.

**Rekomendasi tegas:**
- **Buang `time` dari fitur model prediksi.** Tanpa `time`, prediktor klinis nyata yang valid adalah: **serum_creatinine, ejection_fraction, age, serum_sodium**.
- `time` boleh tetap dipakai di **dashboard EDA / analisis survival**, tapi tidak di form prediksi diagnosis.

---

## 6. Korelasi Antar Fitur

Tidak ada multikolinearitas berbahaya. Satu-satunya pasangan |r| > 0,5 adalah `time ~ DEATH_EVENT` (yang justru masalah leakage di atas). Antar variabel prediktor saling independen — bagus untuk model linear.

Variabel gaya hidup (`smoking`, `diabetes`) dan `sex` korelasinya ~0 terhadap kematian di dataset ini. Jujur: keduanya kemungkinan **tidak signifikan** sebagai prediktor — temuan ini sendiri menarik untuk dibahas di bagian Medical Understanding.

---

## 7. Ringkasan Rekomendasi untuk Proyekmu

1. **Cleaning:** bulatkan `age` & `platelets` (kosmetik); tidak ada imputasi/drop yang diperlukan.
2. **Outlier:** pertahankan, pertimbangkan log-transform pada `creatinine_phosphokinase` & `serum_creatinine`.
3. **Imbalance:** pakai class weighting / SMOTE; evaluasi dengan **Recall, F1, ROC-AUC**, bukan akurasi.
4. **WAJIB: keluarkan `time` dari fitur model prediksi** untuk menghindari kebocoran data.
5. **Fitur prediktor inti:** serum_creatinine, ejection_fraction, age, serum_sodium.
6. **Catatan:** dataset hanya 299 baris (kecil) — gunakan cross-validation, hati-hati klaim generalisasi.
