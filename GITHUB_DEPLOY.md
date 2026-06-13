# Auto-Deploy: GitHub → Hugging Face Space

Setiap `git push` ke branch `main` memicu GitHub Action ([.github/workflows/deploy-hf.yml](.github/workflows/deploy-hf.yml))
yang meng-upload folder `dsp-heart-failure-app/` ke Hugging Face Space (Docker). Space dibuat otomatis bila belum ada.

## 1. Siapkan akun & token
- **HF write token**: https://huggingface.co/settings/tokens → New token → role **Write** → salin (`hf_...`).
- Tentukan **id Space**: `『username-HF-anda』/heart-failure-risk-predictor` (Space-nya akan dibuat otomatis oleh Action).

## 2. Push project ke GitHub
Dari root project (`D:\HeartFailureClinicalRecords`):
```bash
git remote add origin https://github.com/Idheid/HeartFailureClinicalRecords.git
git branch -M main
git push -u origin main
```
> Saat diminta kredensial, gunakan **Personal Access Token GitHub** Anda sebagai password
> (Settings → Developer settings → Tokens). Git sudah di-init & commit awal sudah dibuat.

## 3. Set rahasia & variabel di repo GitHub
Repo → **Settings → Secrets and variables → Actions**:
- Tab **Secrets** → New repository secret: `HF_TOKEN` = write token HF Anda.
- Tab **Variables** → New repository variable: `HF_SPACE_ID` = `username-HF-anda/heart-failure-risk-predictor`.

## 4. Jalankan deploy
- Push apa pun ke `main` (atau buka tab **Actions** → workflow → **Run workflow**).
- Action membuat Space + upload app. Lihat progress di tab **Actions**.

## 5. Set environment di HF Space (sekali saja)
Space → **Settings → Variables and secrets**:
| Nama | Jenis | Nilai |
|------|-------|-------|
| `SUPABASE_URL` | Variable | `https://srqfkdrqumceqystfrnk.supabase.co` |
| `SUPABASE_KEY` | **Secret** | *(anon key — dari chat / Supabase dashboard)* |
| `SUPABASE_TABLE` | Variable | `predictions_log` |
| `LOOKER_EMBED_URL` | Variable | *(dari LOOKER_SETUP.md, setelah dashboard siap)* |

> Env Space ini persisten antar-deploy, jadi cukup diisi sekali. Untuk dashboard Looker, ikuti
> [dsp-heart-failure-app/LOOKER_SETUP.md](dsp-heart-failure-app/LOOKER_SETUP.md).

## Cara kerja auto-deploy selanjutnya
Edit kode → `git commit` → `git push` → Action otomatis re-deploy ke Space. Tidak perlu langkah manual lagi.
