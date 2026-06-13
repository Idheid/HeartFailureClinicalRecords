# Panduan Deploy ke Hugging Face Spaces

App ini siap-deploy sebagai **Docker Space**. Ikuti langkah berikut dengan akun HF Anda.

## 0. Prasyarat
- Akun di https://huggingface.co (gratis).
- `git` terpasang.
- **Write token**: https://huggingface.co/settings/tokens → *New token* → role **Write** → salin (mis. `hf_xxx`).

## 1. Buat Space
1. Buka https://huggingface.co/new-space
2. **Owner**: akun Anda · **Space name**: `heart-failure-risk-predictor`
3. **SDK**: pilih **Docker** → **Blank**
4. **Visibility**: Public → **Create Space**

## 2. Upload kode app
Dari folder `dsp-heart-failure-app/` (folder INI), jalankan di terminal:

```bash
cd dsp-heart-failure-app
git init
git add .
git commit -m "Heart Failure Risk Predictor"
git branch -M main
git remote add origin https://huggingface.co/spaces/<USERNAME>/heart-failure-risk-predictor
git push -u origin main
```
> Saat `git push` meminta password, **tempel Write token** (bukan password akun). Username = username HF Anda.

Alternatif tanpa git: di halaman Space → tab **Files** → **Add file → Upload files**, lalu seret SEMUA isi folder ini (termasuk subfolder `templates/`, `static/`, `artifacts/`, `data/`).

## 3. Set environment variables (Settings → Variables and secrets)
| Nama | Jenis | Nilai |
|------|-------|-------|
| `SUPABASE_URL` | Variable | `https://srqfkdrqumceqystfrnk.supabase.co` |
| `SUPABASE_KEY` | **Secret** | *(anon key — lihat pesan chat / Supabase dashboard)* |
| `SUPABASE_TABLE` | Variable | `predictions_log` |
| `LOOKER_EMBED_URL` | Variable | *(diisi setelah Looker siap — lihat `LOOKER_SETUP.md`)* |

> `SUPABASE_KEY` cukup **anon/publishable key** (aman di server; RLS membatasi hanya INSERT log). Jangan pakai service_role.

## 4. Verifikasi
- Tab **App** akan otomatis build (lihat **Logs** bila perlu). Setelah hijau, app tampil.
- Cek `/predict` (form 11 parameter) dan `/health` (harus `{"status":"ok","model_loaded":true}`).
- Tanpa `SUPABASE_KEY`, prediksi tetap jalan (logging dilewati). Tanpa `LOOKER_EMBED_URL`, Dashboard menampilkan petunjuk.

## Troubleshooting
- **Build gagal saat load model** → pastikan `artifacts/final_model.joblib` ter-upload dan `requirements.txt` memuat `scikit-learn==1.8.0` + `imbalanced-learn==0.14.1` (versi harus cocok agar pickle terbaca).
- **Port** → HF Spaces memakai `app_port: 7860` (sudah diset di `README.md`); jangan diubah.
- **Logging tidak masuk** → cek `SUPABASE_URL`/`SUPABASE_KEY` benar dan tabel `predictions_log` ada.
