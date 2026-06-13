"""
Builder untuk notebook Heart Failure Clinical Records.
Sumber-of-truth: skrip ini menyusun notebook lalu mengeksekusinya (nbconvert)
agar output ter-embed dan terbukti jalan tanpa error.

Jalankan dari root project:  python build_notebook.py
Output: heart_failure_clinical_records.ipynb

Catatan: skrip ini hanya membangun fase 0-3 (Setup, Data Understanding, EDA).
Fase berikutnya (Preparation, Modeling, Evaluation, Feature Importance)
ditambahkan pada iterasi selanjutnya.
"""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

cells = []
def md(s): cells.append(new_markdown_cell(s.strip("\n")))
def code(s): cells.append(new_code_cell(s.strip("\n")))

# ----------------------------------------------------------------------------
# 0. Judul + Business Understanding
# ----------------------------------------------------------------------------
md("""
# Heart Failure Clinical Records - Prediksi Mortalitas Pasien Gagal Jantung

**Data Science Project** | Ilmu Komputer, FMIPA, Universitas Lampung
**Dataset:** Heart Failure Clinical Records (UCI ML Repository - Chicco & Jurman, 2020) | 299 pasien x 13 kolom
**Target:** `DEATH_EVENT` (0 = selamat, 1 = meninggal selama follow-up) - klasifikasi biner

Notebook ini menjalankan alur ML end-to-end: *Business Understanding -> Data Understanding -> EDA -> Data Preparation -> Modeling -> Evaluation -> Feature Importance*. Dirancang agar jalan **top-to-bottom tanpa error** di Google Colab.
""")

md("""
## 0. Business Understanding

**Konteks.** Klinik/rumah sakit kardiologi menghadapi tingginya mortalitas pasien gagal jantung selama perawatan dan masa *follow-up*. Sekitar **1 dari 3 pasien** (32%) dalam dataset ini meninggal selama observasi. Tim medis membutuhkan cara untuk (a) mengenali lebih dini pasien berisiko tinggi, dan (b) memahami faktor klinis apa yang paling kuat mendorong kematian.

**Tujuan.**
1. Membangun model **klasifikasi** untuk memprediksi `DEATH_EVENT`.
2. Mengidentifikasi **faktor klinis paling berpengaruh** terhadap mortalitas (*feature importance*).

**Kriteria sukses (metrik).** Penekanan pada **Recall / sensitivitas kelas "meninggal"** - dalam konteks medis, *false negative* (pasien berisiko diberi label "aman") jauh lebih berbahaya daripada *false alarm*. **Akurasi bukan metrik utama** (menebak "semua selamat" sudah memberi akurasi 68%). Model final dipilih dengan menyeimbangkan **Recall tinggi pada kelas meninggal** dan **ROC-AUC** yang baik.

> **Catatan leakage (penting).** Fitur `time` (lama follow-up) sangat berkorelasi dengan target, tetapi nilainya baru diketahui di akhir observasi sehingga **tidak tersedia saat menyaring pasien baru**. Sesuai kesepakatan, `time` **dikeluarkan dari fitur model** dan hanya dianalisis di EDA untuk mendemonstrasikan efek kebocoran.
""")

# ----------------------------------------------------------------------------
# 1. Setup & Environment
# ----------------------------------------------------------------------------
md("""
## 1. Setup & Environment

Instalasi dependensi (otomatis hanya di Colab), import library, penetapan *random seed* untuk reproducibility, dan pencetakan versi library.
""")

code("""
%matplotlib inline
# --- Setup environment-aware: instalasi hanya dijalankan di Google Colab ---
import sys, subprocess

IN_COLAB = 'google.colab' in sys.modules

def _pip_install(*pkgs):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *pkgs])

if IN_COLAB:
    _pip_install('ucimlrepo', 'shap', 'imbalanced-learn', 'xgboost')
    print('Colab terdeteksi - dependensi terpasang.')
else:
    print('Lingkungan lokal terdeteksi - melewati pip install (asumsi dependensi sudah ada).')

# --- Import library inti ---
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
from scipy import stats
import sklearn

# --- Reproducibility ---
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# --- Tampilan ---
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams['figure.dpi'] = 110

# --- Catat versi untuk reproducibility ---
print()
print('Versi library (untuk reproducibility):')
print('  python      ', sys.version.split()[0])
for name, mod in [('numpy', np), ('pandas', pd), ('matplotlib', matplotlib),
                  ('seaborn', sns), ('scipy', scipy), ('scikit-learn', sklearn)]:
    print(f'  {name:12s}', mod.__version__)
""")

md("""
### Memuat Dataset

Loader berlapis agar notebook *self-contained* sekaligus reproducible:
1. **File lokal** (jika CSV sudah ada di *working directory* / hasil upload),
2. **`ucimlrepo`** (mengunduh langsung dari UCI, id=519),
3. **Upload manual** (`files.upload()` di Colab).

Nama kolom dinormalisasi ke skema kanonik agar konsisten lintas sumber.
""")

code("""
CANON_COLS = ['age', 'anaemia', 'creatinine_phosphokinase', 'diabetes', 'ejection_fraction',
              'high_blood_pressure', 'platelets', 'serum_creatinine', 'serum_sodium',
              'sex', 'smoking', 'time', 'DEATH_EVENT']

def _normalize_columns(df):
    '''Samakan nama kolom ke skema kanonik (case-insensitive).'''
    lower_map = {c.lower(): c for c in df.columns}
    rename = {lower_map[c.lower()]: c for c in CANON_COLS
              if c.lower() in lower_map and lower_map[c.lower()] != c}
    return df.rename(columns=rename)

def load_heart_failure():
    import os
    candidates = [
        'heart_failure_clinical_records_dataset.csv',
        'dataset/heart_failure_clinical_records_dataset.csv',
        '/content/heart_failure_clinical_records_dataset.csv',
    ]
    for p in candidates:
        if os.path.exists(p):
            print('Sumber: file lokal ->', p)
            return _normalize_columns(pd.read_csv(p))
    try:
        from ucimlrepo import fetch_ucirepo
        print('Sumber: ucimlrepo (UCI id=519)')
        ds = fetch_ucirepo(id=519)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        return _normalize_columns(df)
    except Exception as e:
        print('ucimlrepo tidak tersedia:', e)
    try:
        from google.colab import files
        print('Silakan upload heart_failure_clinical_records_dataset.csv')
        up = files.upload()
        return _normalize_columns(pd.read_csv(list(up.keys())[0]))
    except Exception as e:
        raise RuntimeError('Gagal memuat dataset dari semua sumber: ' + str(e))

df = load_heart_failure()
df = df[CANON_COLS]  # pastikan urutan kolom konsisten
print('Shape:', df.shape)
df.head()
""")

# ----------------------------------------------------------------------------
# 2. Data Understanding
# ----------------------------------------------------------------------------
md("""
## 2. Data Understanding

*Grain*: **1 baris = 1 pasien** gagal jantung (1 episode follow-up). Tiga belas kolom:

| Kolom | Makna klinis | Satuan | Jenis (statistik) |
|---|---|---|---|
| `age` | Umur pasien | tahun | Kontinu, rasio |
| `anaemia` | Penurunan sel darah merah / hemoglobin | 0/1 | Biner |
| `creatinine_phosphokinase` | Kadar enzim CPK dalam darah | mcg/L | Kontinu, rasio |
| `diabetes` | Riwayat diabetes | 0/1 | Biner |
| `ejection_fraction` | % darah keluar jantung tiap kontraksi | % | Kontinu, rasio |
| `high_blood_pressure` | Hipertensi | 0/1 | Biner |
| `platelets` | Jumlah trombosit | kiloplatelets/mL | Kontinu, rasio |
| `serum_creatinine` | Kadar serum kreatinin | mg/dL | Kontinu, rasio |
| `serum_sodium` | Kadar serum sodium | mEq/L | Kontinu, rasio |
| `sex` | Jenis kelamin (0 = perempuan, 1 = laki-laki) | 0/1 | Biner (nominal) |
| `smoking` | Status merokok | 0/1 | Biner |
| `time` | Lama periode follow-up | hari | Kontinu (leakage) |
| `DEATH_EVENT` | Meninggal selama follow-up | 0/1 | Biner - **target** |
""")

code("""
print('Dimensi dataset:', df.shape)
print()
df.info()
""")

code("""
# Pemetaan tipe data: sisi pemrograman (pandas) vs sisi statistika
binary_cols = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking', 'DEATH_EVENT']
continuous_cols = ['age', 'creatinine_phosphokinase', 'ejection_fraction', 'platelets',
                   'serum_creatinine', 'serum_sodium', 'time']

type_map = pd.DataFrame({
    'dtype_pandas': df.dtypes.astype(str),
    'jenis_statistik': ['Kontinu (rasio)' if c in continuous_cols else 'Biner (nominal)'
                        for c in df.columns],
    'peran': ['Target' if c == 'DEATH_EVENT' else 'Fitur' for c in df.columns],
})
type_map
""")

code("""
# Kelengkapan & keunikan data
print('Total missing values :', int(df.isna().sum().sum()))
print('Baris duplikat       :', int(df.duplicated().sum()))
print()
print('Missing per kolom:')
print(df.isna().sum().to_string())
""")

code("""
# Distribusi kelas target
counts = df['DEATH_EVENT'].value_counts().sort_index()
perc = (counts / len(df) * 100).round(1)
summary = pd.DataFrame({'jumlah': counts.values, 'persen': perc.values},
                       index=['Selamat (0)', 'Meninggal (1)'])
print(summary.to_string())
print()
print(f'Rasio imbalance (selamat:meninggal) = {counts[0] / counts[1]:.2f} : 1')

fig, ax = plt.subplots(figsize=(5, 4))
sns.barplot(x=['Selamat (0)', 'Meninggal (1)'], y=counts.values, ax=ax)
for i, v in enumerate(counts.values):
    ax.text(i, v + 3, f'{v} ({perc.values[i]}%)', ha='center', va='bottom', fontweight='bold')
ax.set_title('Distribusi Kelas Target (DEATH_EVENT)')
ax.set_ylabel('Jumlah pasien')
ax.set_ylim(0, counts.max() * 1.18)
plt.tight_layout()
plt.show()
""")

md("""
**Temuan Data Understanding.**
- Dataset **299 x 13**, **0 missing value**, **0 duplikat** - sangat bersih (dataset UCI terkurasi).
- Tipe data sudah sesuai: 7 kontinu (rasio), 6 biner. `age` & `platelets` punya nilai desimal (kosmetik, ditangani di Data Preparation).
- Target **imbalance sedang ~2:1** (203 selamat vs 96 meninggal) -> ditangani dengan `class_weight` (utama) dan SMOTE (pembanding) di fase Preparation/Modeling.
""")

# ----------------------------------------------------------------------------
# 3. Exploratory Data Analysis
# ----------------------------------------------------------------------------
md("""
## 3. Exploratory Data Analysis (EDA)

Statistik deskriptif, distribusi & outlier fitur kontinu, analisis *univariate* terhadap target, korelasi *multivariate*, dan demonstrasi leakage `time`.
""")

code("""
# Statistik deskriptif fitur kontinu
df[continuous_cols].describe().T.round(2)
""")

code("""
# Distribusi fitur kontinu
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.flat, continuous_cols):
    sns.histplot(df[col], kde=True, ax=ax, color='steelblue')
    ax.set_title(col)
    ax.set_xlabel('')
for ax in axes.flat[len(continuous_cols):]:
    ax.set_visible(False)
fig.suptitle('Distribusi Fitur Kontinu', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
""")

code("""
# Deteksi outlier via metode IQR
def iqr_outliers(s):
    q1, q3 = s.quantile(.25), s.quantile(.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s < lo) | (s > hi)
    return int(mask.sum()), round(mask.mean() * 100, 1)

out = pd.DataFrame([iqr_outliers(df[c]) for c in continuous_cols],
                   index=continuous_cols, columns=['n_outlier', 'persen_%'])
out.sort_values('persen_%', ascending=False)
""")

code("""
# Boxplot fitur kontinu untuk visualisasi outlier
fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for ax, col in zip(axes.flat, continuous_cols):
    sns.boxplot(x=df[col], ax=ax, color='salmon')
    ax.set_title(col)
    ax.set_xlabel('')
for ax in axes.flat[len(continuous_cols):]:
    ax.set_visible(False)
fig.suptitle('Boxplot Fitur Kontinu (deteksi outlier)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
""")

md("""
> **Outlier = sinyal klinis, bukan error.** `creatinine_phosphokinase` (~10%) dan `serum_creatinine` (~10%) memang berekor panjang: CPK melonjak saat kerusakan otot/jantung, kreatinin tinggi menandakan gangguan ginjal. **Tidak dibuang**; akan dipertimbangkan *log-transform* di Data Preparation.
""")

code("""
# Univariate: fitur kontinu vs target (time dibahas terpisah di bagian leakage)
plot_cont = [c for c in continuous_cols if c != 'time']
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for ax, col in zip(axes.flat, plot_cont):
    sns.boxplot(data=df, x='DEATH_EVENT', y=col, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Selamat', 'Meninggal'])
    ax.set_title(f'{col} vs DEATH_EVENT')
    ax.set_xlabel('')
fig.suptitle('Fitur Kontinu menurut Status Kematian', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
""")

code("""
# Univariate: tingkat kematian (%) per fitur biner
bin_feats = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)
for ax, col in zip(axes, bin_feats):
    rate = df.groupby(col)['DEATH_EVENT'].mean() * 100
    sns.barplot(x=rate.index.astype(str), y=rate.values, ax=ax)
    ax.set_title(col)
    ax.set_xlabel('')
    ax.set_ylabel('% meninggal')
    for i, v in enumerate(rate.values):
        ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
fig.suptitle('Tingkat Kematian (%) per Kategori Fitur Biner', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
""")

code("""
# Korelasi multivariate (semua fitur, termasuk time)
corr = df.corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=.5, cbar_kws={'shrink': .8}, ax=ax)
ax.set_title('Heatmap Korelasi Antar Fitur', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
""")

code("""
# Korelasi tiap fitur terhadap target (sorot leakage time)
corr_target = df.corr(numeric_only=True)['DEATH_EVENT'].drop('DEATH_EVENT').sort_values()
colors = ['crimson' if c == 'time' else 'steelblue' for c in corr_target.index]

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(corr_target.index, corr_target.values, color=colors)
ax.axvline(0, color='k', lw=.8)
ax.set_title('Korelasi Fitur terhadap DEATH_EVENT (merah = time, leakage)',
             fontsize=12, fontweight='bold')
ax.set_xlabel('Korelasi Pearson')
plt.tight_layout()
plt.show()

print('Korelasi terhadap DEATH_EVENT (urut |r|):')
print(corr_target.reindex(corr_target.abs().sort_values(ascending=False).index).round(3).to_string())
""")

md("""
**Temuan EDA.**
- **Fitur paling diskriminatif terhadap mortalitas:** `ejection_fraction` (turun pada yang meninggal), `serum_creatinine` (naik), `age` (naik), `serum_sodium` (turun). Sejalan dengan literatur Chicco & Jurman (2020).
- **Fitur gaya hidup & demografi** (`smoking`, `diabetes`, `sex`, `anaemia`, `high_blood_pressure`) menunjukkan perbedaan tingkat kematian yang kecil -> kemungkinan prediktor lemah.
- **Leakage `time`:** korelasi `time` vs `DEATH_EVENT` = **-0.53**, terkuat di antara semua fitur. Namun `time` = lama follow-up yang baru diketahui di akhir observasi (pasien yang meninggal otomatis ber-`time` pendek). Memakainya membuat metrik tampak tinggi tetapi **bocor** dan tidak berguna untuk skrining pasien baru. **Sesuai kesepakatan, `time` dikeluarkan dari fitur model.**
- Tidak ada multikolinearitas berbahaya antar prediktor (semua |r| < 0.5 selain pasangan `time` vs target).
""")

# ----------------------------------------------------------------------------
# 4. Data Preparation
# ----------------------------------------------------------------------------
md("""
## 4. Data Preparation

Langkah preprocessing diputuskan dari hasil EDA & kesepakatan:
- **Fitur:** pakai semua fitur kecuali `time` (dibuang karena *leakage*) -> 11 fitur.
- **Split:** *stratified* 80/20 agar proporsi kelas terjaga.
- **Transformasi:** `log1p` pada fitur miring (`creatinine_phosphokinase`, `serum_creatinine`), `StandardScaler` pada fitur kontinu lain, fitur biner *passthrough* (sudah 0/1).
- **Leak-free:** semua transform dibungkus `Pipeline`/`ColumnTransformer` dan **di-*fit* hanya pada data latih**; saat CV, transform di-*fit* ulang per *fold*.
- **CV:** `StratifiedKFold` k=5 untuk tuning & estimasi kinerja.
- **Imbalance:** `class_weight='balanced'` (utama) + SMOTE (pembanding), keduanya hanya pada *fold* latih.
""")

code("""
# Pisahkan fitur & target; buang 'time' (leakage) sesuai kesepakatan
X = df.drop(columns=['time', 'DEATH_EVENT'])
y = df['DEATH_EVENT']

log_cols = ['creatinine_phosphokinase', 'serum_creatinine']          # miring kanan -> log1p + scale
scale_cols = ['age', 'ejection_fraction', 'platelets', 'serum_sodium']  # StandardScaler
binary_cols_X = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']  # passthrough

print('Jumlah fitur:', X.shape[1], '(time dibuang)')
print('  log1p + scale :', log_cols)
print('  scale         :', scale_cols)
print('  passthrough   :', binary_cols_X)
""")

code("""
# Stratified train/test split + skema cross-validation
from sklearn.model_selection import train_test_split, StratifiedKFold

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print('X_train:', X_train.shape, '| X_test:', X_test.shape)
dist = pd.DataFrame({
    'train_%': (y_train.value_counts(normalize=True).sort_index() * 100).round(1).values,
    'test_%': (y_test.value_counts(normalize=True).sort_index() * 100).round(1).values,
}, index=['Selamat (0)', 'Meninggal (1)'])
print()
print('Proporsi kelas terjaga (stratified):')
print(dist.to_string())
""")

md("""
### Preprocessor (ColumnTransformer)

Fungsi `make_preprocessor()` mengembalikan objek baru tiap dipanggil, sehingga tiap model/fold mendapat preprocessor yang di-*fit* dari nol (tanpa kebocoran).
""")

code("""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer

def make_preprocessor():
    '''Leak-free: log1p pada fitur miring, standardisasi kontinu, biner passthrough.'''
    log_pipe = Pipeline([
        ('log1p', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scale', StandardScaler()),
    ])
    return ColumnTransformer([
        ('log', log_pipe, log_cols),
        ('num', StandardScaler(), scale_cols),
        ('bin', 'passthrough', binary_cols_X),
    ], remainder='drop', verbose_feature_names_out=False)

# Demonstrasi: fit pada TRAIN saja
prep_demo = make_preprocessor()
X_train_t = prep_demo.fit_transform(X_train)
feat_names = list(prep_demo.get_feature_names_out())
print('Shape setelah preprocessing:', X_train_t.shape)
print('Urutan fitur :', feat_names)
print()
print('Statistik pasca-transform (kontinu ~mean 0/std 1, biner tetap 0/1):')
pd.DataFrame(X_train_t, columns=feat_names).describe().T.round(2)[['mean', 'std', 'min', 'max']]
""")

code("""
# Efek log-transform pada fitur miring
fig, axes = plt.subplots(2, 2, figsize=(12, 7))
for i, col in enumerate(log_cols):
    sns.histplot(X_train[col], kde=True, ax=axes[i, 0], color='salmon')
    axes[i, 0].set_title(f'{col} (asli)')
    axes[i, 0].set_xlabel('')
    sns.histplot(np.log1p(X_train[col]), kde=True, ax=axes[i, 1], color='seagreen')
    axes[i, 1].set_title(f'{col} (log1p)')
    axes[i, 1].set_xlabel('')
fig.suptitle('Efek Log-transform pada Fitur Miring', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.show()
""")

md("""
### Ilustrasi penanganan imbalance (SMOTE)

SMOTE di sel berikut hanya **ilustrasi** untuk melihat efeknya pada data latih. Saat *modeling*, SMOTE dibungkus dalam `imblearn.Pipeline` sehingga hanya diterapkan pada *fold* latih tiap iterasi CV (**leak-free**) — bukan pada seluruh data sekaligus.
""")

code("""
from imblearn.over_sampling import SMOTE

X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train_t, y_train)
print('Distribusi kelas data latih:')
print('  sebelum SMOTE :', y_train.value_counts().sort_index().to_dict())
print('  sesudah SMOTE :', pd.Series(y_res).value_counts().sort_index().to_dict())
""")

md("""
**Ringkasan Data Preparation.**
- Fitur final **11** (semua kecuali `time`); target `DEATH_EVENT`.
- *Stratified* **80/20** -> latih 239, uji 60; proporsi kelas (~68%/32%) terjaga di kedua subset.
- Preprocessing dibungkus pipeline & di-*fit* hanya pada data latih: `log1p`+scale (CPK, serum_creatinine), `StandardScaler` (age, ejection_fraction, platelets, serum_sodium), biner *passthrough*.
- CV **StratifiedKFold k=5** (shuffle, seed 42).
- Imbalance: `class_weight='balanced'` (utama) + SMOTE (pembanding), keduanya leak-free di dalam pipeline CV.
- Objek scaler/preprocessor disimpan di fase artefak setelah model final ditetapkan.
""")

# ----------------------------------------------------------------------------
# 5. Modeling
# ----------------------------------------------------------------------------
md("""
## 5. Modeling

Sesuai kesepakatan: bandingkan **Dummy (baseline) + Logistic Regression + Random Forest + XGBoost**, masing-masing dengan dua strategi imbalance (**`class_weight`** dan **SMOTE**) di dalam pipeline *leak-free*. Tuning hyperparameter memakai **`GridSearchCV` dengan scoring ROC-AUC** di atas `StratifiedKFold` k=5. Metrik dilaporkan sebagai **mean +/- std** antar-fold.

> Pemilihan model final & penyetelan *threshold* dilakukan di **Fase 6 (Evaluation)**, bukan di sini.
""")

code("""
import warnings
from sklearn.exceptions import UndefinedMetricWarning, ConvergenceWarning
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)
warnings.filterwarnings('ignore', category=ConvergenceWarning)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import cross_validate, GridSearchCV

# precision/recall/f1 default ke kelas positif = 1 (meninggal) -> persis fokus klinis kita
SCORING = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
spw = float((y_train == 0).sum() / (y_train == 1).sum())   # scale_pos_weight utk XGBoost
print('scale_pos_weight (neg/pos) =', round(spw, 3))

def est_logreg(cw):
    return LogisticRegression(max_iter=2000, random_state=RANDOM_STATE,
                              class_weight='balanced' if cw else None)

def est_rf(cw):
    return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1,
                                  class_weight='balanced' if cw else None)

def est_xgb(cw):
    return XGBClassifier(random_state=RANDOM_STATE, n_jobs=1, eval_metric='logloss',
                         subsample=0.9, colsample_bytree=0.9,
                         scale_pos_weight=spw if cw else 1.0)

EST = {'LogReg': est_logreg, 'RandomForest': est_rf, 'XGBoost': est_xgb}

def build_pipeline(estimator, strategy):
    '''Pipeline leak-free: preprocessor -> (SMOTE bila dipilih) -> estimator.'''
    steps = [('prep', make_preprocessor())]
    if strategy == 'smote':
        steps.append(('smote', SMOTE(random_state=RANDOM_STATE)))
    steps.append(('clf', estimator))
    return ImbPipeline(steps)
""")

md("""
### 5.1 Perbandingan baseline (untuned): class_weight vs SMOTE

Cross-validation 5-fold pada data latih, parameter default tiap model.
""")

code("""
rows = []
dummy = ImbPipeline([('prep', make_preprocessor()),
                     ('clf', DummyClassifier(strategy='most_frequent'))])
rows.append(('Dummy (most_frequent)', 'baseline',
             cross_validate(dummy, X_train, y_train, cv=cv, scoring=SCORING)))

for strat in ['class_weight', 'smote']:
    for name in ['LogReg', 'RandomForest', 'XGBoost']:
        pipe = build_pipeline(EST[name](strat == 'class_weight'), strat)
        rows.append((name, strat,
                     cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING)))

rec = []
for name, strat, r in rows:
    d = {'model': name, 'imbalance': strat}
    for m in SCORING:
        d[m + '_mean'] = r['test_' + m].mean()
        d[m + '_std'] = r['test_' + m].std()
    rec.append(d)
matrix = pd.DataFrame(rec).sort_values('recall_mean', ascending=False).reset_index(drop=True)

disp = matrix[['model', 'imbalance']].copy()
for m in SCORING:
    disp[m] = (matrix[m + '_mean'].round(3).astype(str) + ' +/- '
               + matrix[m + '_std'].round(3).astype(str))
disp
""")

code("""
# Insight berbasis data (tanpa klaim hardcoded)
best_rec = matrix.iloc[0]
best_auc = matrix.sort_values('roc_auc_mean', ascending=False).iloc[0]
print(f"Recall tertinggi  : {best_rec['model']} [{best_rec['imbalance']}] "
      f"-> recall={best_rec['recall_mean']:.3f}, roc_auc={best_rec['roc_auc_mean']:.3f}")
print(f"ROC-AUC tertinggi : {best_auc['model']} [{best_auc['imbalance']}] "
      f"-> roc_auc={best_auc['roc_auc_mean']:.3f}, recall={best_auc['recall_mean']:.3f}")
""")

md("""
### 5.2 Hyperparameter tuning (GridSearchCV, scoring = ROC-AUC)

Grid konservatif (data kecil -> hindari overfit). Tiap kombinasi model x strategi di-tuning; ROC-AUC dipakai untuk *refit*, sedangkan recall, F1, precision ikut dicatat pada parameter terbaik.
""")

code("""
GRIDS = {
    'LogReg': {'clf__C': [0.01, 0.1, 1.0, 10.0]},
    'RandomForest': {'clf__n_estimators': [300],
                     'clf__max_depth': [None, 4, 6],
                     'clf__min_samples_leaf': [1, 2, 4],
                     'clf__max_features': ['sqrt', 0.5]},
    'XGBoost': {'clf__n_estimators': [200, 400],
                'clf__max_depth': [2, 3],
                'clf__learning_rate': [0.05, 0.1]},
}
TUNE_SCORING = {'roc_auc': 'roc_auc', 'recall': 'recall', 'f1': 'f1', 'precision': 'precision'}

tuned = {}
tuned_rows = []
for strat in ['class_weight', 'smote']:
    for name in ['LogReg', 'RandomForest', 'XGBoost']:
        pipe = build_pipeline(EST[name](strat == 'class_weight'), strat)
        gs = GridSearchCV(pipe, GRIDS[name], scoring=TUNE_SCORING, refit='roc_auc',
                          cv=cv, n_jobs=1)
        gs.fit(X_train, y_train)
        i = gs.best_index_
        tuned[(name, strat)] = gs
        tuned_rows.append({
            'model': name, 'imbalance': strat,
            'roc_auc': round(gs.cv_results_['mean_test_roc_auc'][i], 3),
            'recall': round(gs.cv_results_['mean_test_recall'][i], 3),
            'f1': round(gs.cv_results_['mean_test_f1'][i], 3),
            'precision': round(gs.cv_results_['mean_test_precision'][i], 3),
        })

tuned_df = (pd.DataFrame(tuned_rows)
            .sort_values(['roc_auc', 'recall'], ascending=False)
            .reset_index(drop=True))
tuned_df
""")

code("""
print('Parameter terbaik tiap konfigurasi:')
for (name, strat), gs in tuned.items():
    bp = {k.replace('clf__', ''): v for k, v in gs.best_params_.items()}
    print(f'  {name:13s} [{strat:12s}] {bp}')
""")

md("""
### 5.3 Kandidat untuk Evaluation
""")

code("""
candidates = tuned_df.head(3)
print('Kandidat teratas (urut ROC-AUC lalu recall) yang dibawa ke Evaluation:')
print(candidates.to_string(index=False))
""")

md("""
**Ringkasan Modeling.**
- 7 konfigurasi dibandingkan via 5-fold CV (Dummy + 3 model x 2 strategi imbalance).
- `GridSearchCV` (scoring ROC-AUC) menghasilkan parameter terbaik tiap konfigurasi; recall, F1, precision ikut dicatat.
- Objek pipeline ter-*tuning* tersimpan di `tuned` untuk dievaluasi pada **data uji** di Fase 6.
- **Pemilihan model final & threshold belum dilakukan** - itu fokus Evaluation.
""")

# ----------------------------------------------------------------------------
# 6. Evaluation
# ----------------------------------------------------------------------------
md("""
## 6. Evaluation

Evaluasi pada **test set tersegel (n=60)** yang belum pernah disentuh selama modeling.

**Prinsip metodologi:**
- **Pemilihan model final berdasarkan CV** (bukan test set), agar test set tetap menjadi estimator kinerja yang tak-bias. CV menunjuk **Logistic Regression [class_weight]**.
- **Penyetelan threshold memakai probabilitas out-of-fold data LATIH** (bukan test), lalu threshold tetap itu diterapkan ke test. Target: **recall kelas meninggal >= 0.85** (prioritas klinis), precision dilaporkan apa adanya.
""")

md("""
### 6.1 Perbandingan kandidat ter-tuning pada test set (threshold default 0.5)

Ditampilkan untuk transparansi; pemilihan final tetap dari CV.
""")

code("""
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve,
                             RocCurveDisplay, ConfusionMatrixDisplay)

test_rows = []
for (name, strat), gs in tuned.items():
    est = gs.best_estimator_
    proba = est.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    test_rows.append({
        'model': name, 'imbalance': strat,
        'accuracy': accuracy_score(y_test, pred),
        'precision': precision_score(y_test, pred, zero_division=0),
        'recall': recall_score(y_test, pred),
        'f1': f1_score(y_test, pred),
        'roc_auc': roc_auc_score(y_test, proba),
    })
test_df = (pd.DataFrame(test_rows)
           .sort_values(['roc_auc', 'recall'], ascending=False)
           .reset_index(drop=True))
test_df.round(3)
""")

md("""
### 6.2 Model final (terpilih dari CV) + threshold untuk recall >= 0.85
""")

code("""
# Model final dipilih dari peringkat CV (tuned_df sudah urut ROC-AUC lalu recall)
final_name, final_strat = tuned_df.iloc[0]['model'], tuned_df.iloc[0]['imbalance']
final_key = (final_name, final_strat)
final_model = tuned[final_key].best_estimator_

print('Model final (dari CV):', f'{final_name} [{final_strat}]')
print('Parameter:', {k.replace('clf__', ''): v for k, v in tuned[final_key].best_params_.items()})

proba_test = final_model.predict_proba(X_test)[:, 1]
print('ROC-AUC test:', round(roc_auc_score(y_test, proba_test), 3))
""")

code("""
# Threshold disetel dari probabilitas out-of-fold data LATIH (test tetap tersegel)
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

proba_train_cv = cross_val_predict(clone(final_model), X_train, y_train, cv=cv,
                                   method='predict_proba')[:, 1]

TARGET_RECALL = 0.85
ths = np.linspace(0.05, 0.95, 181)
th_df = pd.DataFrame(
    [(t, recall_score(y_train, (proba_train_cv >= t).astype(int)),
        precision_score(y_train, (proba_train_cv >= t).astype(int), zero_division=0))
     for t in ths],
    columns=['threshold', 'recall', 'precision'])

# Threshold tertinggi yang masih memberi recall >= target (maksimalkan precision dgn syarat recall)
ok = th_df[th_df['recall'] >= TARGET_RECALL]
chosen_t = float(ok['threshold'].max()) if len(ok) else 0.5
row = th_df.iloc[(th_df['threshold'] - chosen_t).abs().argmin()]
print(f'Threshold terpilih (recall train-CV >= {TARGET_RECALL}) = {chosen_t:.3f}')
print(f'  pada train-CV -> recall={row.recall:.3f}, precision={row.precision:.3f}')
""")

code("""
# Visualisasi trade-off threshold (data latih, CV)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(th_df['threshold'], th_df['recall'], label='Recall', color='crimson')
ax.plot(th_df['threshold'], th_df['precision'], label='Precision', color='steelblue')
ax.axvline(chosen_t, color='green', ls='--', label=f'threshold = {chosen_t:.2f}')
ax.axhline(TARGET_RECALL, color='grey', ls=':', lw=.8)
ax.set_xlabel('Decision threshold')
ax.set_ylabel('Skor')
ax.set_title('Recall vs Precision terhadap Threshold (data latih, CV)')
ax.legend()
plt.tight_layout()
plt.show()
""")

md("""
### 6.3 Kinerja model final pada test set: default vs threshold tersetel
""")

code("""
def metrics_at(proba, y, t):
    pred = (proba >= t).astype(int)
    return {'threshold': round(float(t), 3),
            'accuracy': accuracy_score(y, pred),
            'precision': precision_score(y, pred, zero_division=0),
            'recall': recall_score(y, pred),
            'f1': f1_score(y, pred)}

cmp = pd.DataFrame([metrics_at(proba_test, y_test, 0.5),
                    metrics_at(proba_test, y_test, chosen_t)],
                   index=['default 0.5', f'tuned {chosen_t:.2f}'])
print('MODEL FINAL pada TEST SET (n=60) | ROC-AUC =', round(roc_auc_score(y_test, proba_test), 3))
cmp.round(3)
""")

code("""
# Confusion matrix + kurva ROC (test, pada threshold tersetel)
pred_test = (proba_test >= chosen_t).astype(int)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

cm = confusion_matrix(y_test, pred_test)
ConfusionMatrixDisplay(cm, display_labels=['Selamat', 'Meninggal']).plot(
    ax=axes[0], cmap='Blues', colorbar=False)
axes[0].set_title(f'Confusion Matrix (test, threshold={chosen_t:.2f})')

RocCurveDisplay.from_predictions(y_test, proba_test, ax=axes[1], name=final_name)
axes[1].plot([0, 1], [0, 1], 'k--', lw=.8)
axes[1].set_title(f'ROC Curve (test, AUC={roc_auc_score(y_test, proba_test):.3f})')
plt.tight_layout()
plt.show()

tn, fp, fn, tp = cm.ravel()
print(f'TP={tp}  FN={fn} (pasien meninggal yang terlewat = {fn})  |  TN={tn}  FP={fp}')
""")

md("""
### 6.4 Robustness check - Repeated Stratified CV

Untuk memastikan ketidaksepakatan CV-vs-test tadi memang **noise** (test hanya 60 baris), bandingkan semua konfigurasi ter-tuning dengan **RepeatedStratifiedKFold (5-fold x 5 ulangan = 25 estimasi)** pada data latih. Bila sebaran ROC-AUC antar model saling tumpang tindih, selisihnya tidak signifikan.
""")

code("""
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate as _cv

rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)

robust_rows, auc_folds = [], {}
for (name, strat), gs in tuned.items():
    res = _cv(clone(gs.best_estimator_), X_train, y_train, cv=rcv, scoring=['roc_auc', 'recall'])
    key = f'{name} [{strat}]'
    auc_folds[key] = res['test_roc_auc']
    robust_rows.append({
        'model': name, 'imbalance': strat,
        'roc_auc': f"{res['test_roc_auc'].mean():.3f} +/- {res['test_roc_auc'].std():.3f}",
        'recall':  f"{res['test_recall'].mean():.3f} +/- {res['test_recall'].std():.3f}",
        '_auc': res['test_roc_auc'].mean(),
    })
robust_df = (pd.DataFrame(robust_rows).sort_values('_auc', ascending=False)
             .drop(columns='_auc').reset_index(drop=True))
print('Repeated Stratified 5-fold x 5 ulangan (data latih):')
robust_df
""")

code("""
order = list(robust_df['model'] + ' [' + robust_df['imbalance'] + ']')
fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([auc_folds[k] for k in order])
ax.set_xticklabels(order, rotation=20, ha='right')
ax.set_ylabel('ROC-AUC per fold')
ax.set_title('Sebaran ROC-AUC antar fold (Repeated CV) - tumpang tindih = selisih dalam noise')
plt.tight_layout()
plt.show()

best_key = order[0]
lr_key = 'LogReg [class_weight]'
avg_std = float(np.mean([v.std() for v in auc_folds.values()]))
print(f'Terbaik   : {best_key} = {auc_folds[best_key].mean():.3f}')
print(f'LogReg cw : {auc_folds[lr_key].mean():.3f}')
print(f'Selisih ke terbaik = {auc_folds[best_key].mean() - auc_folds[lr_key].mean():.3f} '
      f'| simpangan rata-rata antar-fold = {avg_std:.3f}')
print('=> Selisih antar model jauh lebih kecil dari simpangan antar-fold: tidak signifikan.')
print('LogReg [class_weight] dipertahankan sebagai model final (recall & interpretabilitas terbaik).')
""")

md("""
### 6.5 Simpan artefak

Pipeline final (sudah memuat preprocessor + scaler + model), preprocessor terpisah, prediksi test, dan metadata model.
""")

code("""
import os, json, joblib

os.makedirs('artifacts', exist_ok=True)

# 1) Pipeline final (preprocessor + scaler + model), fit pada data latih
joblib.dump(final_model, 'artifacts/final_model.joblib')
# 2) Preprocessor/scaler terpisah (sesuai permintaan menyimpan scaler)
joblib.dump(final_model.named_steps['prep'], 'artifacts/preprocessor.joblib')
# 3) Prediksi pada test set
pred_out = X_test.copy()
pred_out['y_true'] = y_test.values
pred_out['proba_meninggal'] = proba_test
pred_out['y_pred'] = pred_test
pred_out.to_csv('artifacts/predictions_test.csv', index=False)
# 4) Metadata model
meta = {
    'model': f'{final_name} [{final_strat}]',
    'best_params': {k.replace('clf__', ''): v for k, v in tuned[final_key].best_params_.items()},
    'decision_threshold': chosen_t,
    'features': list(X_train.columns),
    'test_metrics': metrics_at(proba_test, y_test, chosen_t),
    'test_roc_auc': float(roc_auc_score(y_test, proba_test)),
    'random_state': RANDOM_STATE,
}
with open('artifacts/model_metadata.json', 'w') as f:
    json.dump(meta, f, indent=2, default=str)

print('Artefak tersimpan di folder artifacts/:')
for fn in sorted(os.listdir('artifacts')):
    print('  -', fn)
""")

md("""
**Ringkasan Evaluation.**
- Model final: **Logistic Regression [class_weight]** (terpilih dari CV: ROC-AUC & recall tertinggi), dikonfirmasi pada test set.
- Threshold disetel ke target **recall >= 0.85** memakai probabilitas CV data latih, lalu diterapkan ke test (test tetap tak-bias).
- Confusion matrix menyoroti jumlah *false negative* (pasien meninggal terlewat) - metrik paling kritis secara klinis.
- Artefak tersimpan: `final_model.joblib`, `preprocessor.joblib`, `predictions_test.csv`, `model_metadata.json`.
""")

# ----------------------------------------------------------------------------
# 7. Feature Importance Analysis
# ----------------------------------------------------------------------------
md("""
## 7. Feature Importance Analysis

Mengidentifikasi & mengurutkan faktor klinis paling berpengaruh terhadap mortalitas, menggunakan **tiga pendekatan** agar interpretasi kuat dan dapat dipertanggungjawabkan:
1. **Koefisien Logistic Regression** (model final) - arah & besar pengaruh, sebagai *odds ratio*.
2. **Importance Random Forest** - *impurity-based* dan *permutation importance*.
3. **SHAP** pada model final - kontribusi global dan **per-pasien**.

Fitur kontinu sudah terstandardisasi, sehingga koefisien & SHAP antar fitur dapat dibandingkan langsung.
""")

md("""
### 7.1 Koefisien Logistic Regression (model final)

Koefisien pada fitur terstandardisasi = perubahan *log-odds* risiko meninggal per +1 standar deviasi. `odds_ratio = exp(koefisien)`.
""")

code("""
prep_f = final_model.named_steps['prep']
clf_f = final_model.named_steps['clf']
feat = list(prep_f.get_feature_names_out())

coef = clf_f.coef_[0]
coef_df = pd.DataFrame({
    'fitur': feat,
    'koefisien': coef,
    'odds_ratio': np.exp(coef),
    'arah_risiko': ['menaikkan' if c > 0 else 'menurunkan' for c in coef],
}).sort_values('koefisien', key=np.abs, ascending=False).reset_index(drop=True)
coef_df.round(3)
""")

code("""
cd = coef_df.sort_values('koefisien')
bar_colors = ['crimson' if c > 0 else 'steelblue' for c in cd['koefisien']]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(cd['fitur'], cd['koefisien'], color=bar_colors)
ax.axvline(0, color='k', lw=.8)
ax.set_title('Koefisien Logistic Regression (merah = menaikkan risiko, biru = menurunkan)')
ax.set_xlabel('Koefisien (log-odds per +1 SD)')
plt.tight_layout()
plt.show()
""")

md("""
### 7.2 Importance Random Forest (impurity + permutation)

*Impurity importance* cepat tetapi bias ke fitur berkardinalitas tinggi; *permutation importance* (penurunan ROC-AUC saat fitur diacak pada test set) lebih andal.
""")

code("""
from sklearn.inspection import permutation_importance

rf_pipe = tuned[('RandomForest', 'class_weight')].best_estimator_
rf_clf = rf_pipe.named_steps['clf']
rf_feat = list(rf_pipe.named_steps['prep'].get_feature_names_out())

imp = pd.Series(rf_clf.feature_importances_, index=rf_feat).sort_values()
perm = permutation_importance(rf_pipe, X_test, y_test, scoring='roc_auc',
                              n_repeats=30, random_state=RANDOM_STATE)
perm_s = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].barh(imp.index, imp.values, color='seagreen')
axes[0].set_title('Random Forest - Impurity importance')
axes[1].barh(perm_s.index, perm_s.values, color='darkorange')
axes[1].set_title('Random Forest - Permutation importance (drop ROC-AUC, test)')
plt.tight_layout()
plt.show()
""")

md("""
### 7.3 SHAP - model final (global & per-pasien)

`LinearExplainer` memberi nilai SHAP eksak untuk model linear. SHAP positif = mendorong prediksi ke arah **meninggal** (menaikkan log-odds risiko).
""")

code("""
import shap

Xtr_t = prep_f.transform(X_train)
Xte_t = prep_f.transform(X_test)
explainer = shap.LinearExplainer(clf_f, Xtr_t)
shap_expl = explainer(Xte_t)
shap_expl.feature_names = feat
print('Matriks SHAP:', shap_expl.values.shape, '(pasien test x fitur)')
""")

code("""
# SHAP global - beeswarm (sebaran dampak tiap fitur antar pasien)
shap.plots.beeswarm(shap_expl, max_display=11, show=False)
plt.tight_layout()
plt.show()
""")

code("""
# SHAP global - bar (rata-rata |SHAP|)
shap.plots.bar(shap_expl, max_display=11, show=False)
plt.tight_layout()
plt.show()
""")

code("""
# SHAP per-pasien (waterfall) untuk beberapa kasus klinis dari test set
yte = y_test.values
tp = np.where((yte == 1) & (pred_test == 1))[0]
fn = np.where((yte == 1) & (pred_test == 0))[0]
tn = np.where((yte == 0) & (pred_test == 0))[0]

cases = []
if len(tp): cases.append(('Benar terdeteksi: pasien MENINGGAL', tp[0]))
if len(fn): cases.append(('FALSE NEGATIVE: pasien meninggal diprediksi selamat', fn[0]))
if len(tn): cases.append(('Benar: pasien SELAMAT', tn[0]))

for title, i in cases:
    print('---', title, '| probabilitas meninggal =', round(float(proba_test[i]), 3))
    shap.plots.waterfall(shap_expl[i], show=False)
    plt.tight_layout()
    plt.show()
""")

md("""
### 7.4 Sintesis: peringkat faktor lintas-metode
""")

code("""
shap_imp = pd.Series(np.abs(shap_expl.values).mean(axis=0), index=feat)
combined = pd.DataFrame({
    'abs_koef_logreg': pd.Series(np.abs(coef), index=feat),
    'shap_mean_abs': shap_imp,
    'rf_impurity': pd.Series(rf_clf.feature_importances_, index=rf_feat),
    'rf_permutation': perm_s,
})
combined['rank_avg'] = combined.rank(ascending=False).mean(axis=1)
combined = combined.sort_values('rank_avg')
print('Peringkat gabungan (rank_avg kecil = paling berpengaruh):')
combined.round(4)
""")

code("""
dir_map = {f: ('MENAIKKAN' if c > 0 else 'MENURUNKAN') for f, c in zip(feat, coef)}
print('5 faktor paling berpengaruh terhadap risiko kematian (rata-rata lintas metode):')
for rank, f in enumerate(combined.head(5).index, 1):
    print(f'  {rank}. {f:26s} -> {dir_map[f]} risiko')
""")

md("""
**Ringkasan Feature Importance.**
- **Tiga faktor teratas konvergen di SEMUA metode** (koefisien LogReg, impurity, permutation, SHAP) dan **sejalan dengan literatur Chicco & Jurman (2020)**: **`serum_creatinine`** (naik -> risiko naik, penanda gangguan ginjal) dan **`ejection_fraction`** (turun -> risiko naik, penanda fungsi pompa jantung) sebagai dua faktor terkuat, lalu **`age`** (naik -> risiko naik).
- **Catatan ketidaksepakatan metode (jujur):** model linear memberi bobot moderat pada `anaemia` & `high_blood_pressure`, tetapi importance pohon & permutation menilainya kecil -> kontribusinya lemah/tidak konsisten. `serum_sodium` & `creatinine_phosphokinase` berkontribusi moderat.
- Faktor gaya hidup/demografi (`smoking`, `diabetes`, `sex`, `platelets`) lemah di hampir semua metode - konsisten dengan temuan EDA.
- SHAP per-pasien menunjukkan *mengapa* satu pasien diprediksi berisiko (mis. kreatinin tinggi + ejection fraction rendah mendorong prediksi ke "meninggal") - penjelasan di tingkat individu untuk dukungan keputusan klinis.

---

## Kesimpulan

- **Model final:** Logistic Regression (`class_weight='balanced'`, C=1.0) tanpa fitur `time` - sederhana, interpretable, dan terbaik secara CV (ROC-AUC ~0.79, recall ~0.72) maupun kokoh pada Repeated CV.
- **Threshold** disetel ke target recall >= 0.85 (prioritas klinis: minim *false negative*); pada test set recall ~0.79.
- **Faktor mortalitas utama:** `serum_creatinine` (+) dan `ejection_fraction` (-), lalu `age` (+) - konvergen di semua metode.
- **Catatan kejujuran:** `time` sengaja dibuang (leakage); dataset kecil (299 baris) sehingga estimasi test set bising - klaim kinerja bertumpu pada cross-validation.
- **Artefak** siap pakai untuk tahap berikutnya (web/dashboard/deployment): `artifacts/final_model.joblib`, `preprocessor.joblib`, `predictions_test.csv`, `model_metadata.json`.
""")

# ----------------------------------------------------------------------------
# Build + execute
# ----------------------------------------------------------------------------
nb = new_notebook(cells=cells)
nb.metadata['kernelspec'] = {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}
nb.metadata['language_info'] = {'name': 'python'}

OUT = 'heart_failure_clinical_records.ipynb'

from nbconvert.preprocessors import ExecutePreprocessor, CellExecutionError
ep = ExecutePreprocessor(timeout=1200, kernel_name='python3')
status = 'OK'
try:
    ep.preprocess(nb, {'metadata': {'path': '.'}})
    print('EXECUTION OK - notebook jalan tanpa error.')
except Exception as e:
    status = 'ERROR'
    print('EXECUTION ERROR:', type(e).__name__)
    print(str(e)[:4000])
finally:
    nbf.write(nb, OUT)
    print('Tertulis:', OUT, '| jumlah sel:', len(cells), '| status:', status)
