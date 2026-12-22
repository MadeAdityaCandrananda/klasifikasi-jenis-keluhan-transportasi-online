# Project UAS NLP: Klasifikasi Jenis Keluhan Transportasi Online (Pipeline Offline & Online)

**Made Aditya Candrananda (2313231039)**, Informatika IF23A, Pemrosesan Bahasa Alami (MKP04), UHN I Gusti Bagus Sugriwa Denpasar.

Proyek ini adalah kelanjutan UTS. Topik dan penggunanya tetap sama: tim Customer Service / operasional aplikasi transportasi online (Gojek, Grab, Maxim) yang ingin memilah keluhan pengguna secara otomatis ke 6 kategori: **Driver, Aplikasi, Pembayaran, Order, Promo, Lainnya**.

| | |
|---|---|
| Input | Teks keluhan berbahasa Indonesia (formal/informal) |
| Output | Kategori keluhan, confidence, top-3 kategori, kata yang dikenali, peringatan jika model ragu |
| Model demo | **v2**: TF-IDF char_wb (2–5) + Logistic Regression (C=10), tag git `model-v2` |
| Metrik utama | Macro-F1 + confusion matrix |

## Hasil singkat

| Set uji | v1 (sebelum umpan balik) | v2 (sesudah umpan balik) |
|---|---|---|
| Test held-out (119 teks, kalimat dasar tidak pernah dilihat) | 0.752 | 0.747 |
| Data uji baru (90 teks ditulis baru, bukan dari template) | 0.666 | **0.753** |
| Slang check (18 teks singkatan/slang) | 0.655 | **0.892** |
| Baseline NB + TF-IDF UTS, test held-out | 0.469 | 0.458 |
| Split acak versi UTS (bocor, hanya pembanding) | 0.993 | 1.000 |

Angka 0.99 pada split acak UTS **tidak valid**: 100% teks test UTS punya kalimat dasar yang sama dengan teks di train. Karena itu UAS memakai *group split* (lihat bagian Perbaikan dari UTS).

## Struktur repositori

```
├── data/
│   ├── raw/keluhan_transportasi_online.csv     # dataset UTS (900 teks, 6 kelas, sintetis)
│   ├── processed/data_bersih_v1.csv, _v2.csv   # teks setelah preprocessing + grup + split
│   ├── new_test/data_uji_baru.csv              # 90 data uji BARU (15/kelas), tidak dipakai melatih/menyetel
│   ├── new_test/slang_check.csv                # 18 teks slang untuk cek perbaikan
│   └── feedback/
│       ├── demo_session_inputs.csv             # 25 input sesi demo (+ label koreksi pengguna)
│       └── feedback_corrections.csv            # 8 koreksi dari demo v1 -> dipakai melatih v2
├── src/
│   ├── preprocessing.py                        # aturan preprocessing bersama offline/online + kunci near-duplicate
│   ├── offline_train.py                        # PIPELINE OFFLINE (data → split → TF-IDF → latih → evaluasi → simpan)
│   └── benchmark_and_compare.py                # waktu respons + perbandingan v1 vs v2 + grafik
├── app/
│   ├── inference.py                            # PIPELINE ONLINE: muat model, validasi, prediksi, log, umpan balik
│   ├── app_streamlit.py                        # aplikasi web lokal (Streamlit)
│   ├── predict_cli.py                          # aplikasi CLI (satu prediksi / interaktif)
│   └── demo_session.py                         # sesi demo terekam: prediksi + koreksi → umpan balik
├── models/
│   ├── v1/  model.joblib, preprocessing_rules.json, label_map.json, config.json, train_vocab.json
│   └── v2/  (sama, versi sesudah umpan balik, DIPAKAI DEMO)
├── reports/
│   ├── v1/, v2/  hasil_validasi.csv, hasil_evaluasi.csv, classification_report.txt,
│   │             confusion_matrix_*.png/.csv, kesalahan_model_terpilih.csv, demo_session_result.csv
│   ├── before_after.csv, response_time.csv
│   └── figures/  diagram offline/online, perbandingan model, sebelum–sesudah
├── logs/
│   ├── log_demo.csv                            # log anonim: waktu, hash input, teks ter-masking, prediksi, response_ms
│   └── feedback.csv                            # umpan balik/koreksi pengguna
├── uts/                                        # kode UTS asli (pembuatan dataset & pipeline UTS)
├── run_all.sh                                  # menjalankan ulang seluruh siklus
├── requirements.txt
└── README.md
```

### Fungsi berkas model (`models/<versi>/`)

| Berkas | Isi |
|---|---|
| `model.joblib` | `sklearn.Pipeline` berisi TF-IDF vectorizer (di-fit hanya pada train) + classifier terlatih |
| `preprocessing_rules.json` | Aturan preprocessing (stopword, stemming, kamus slang) yang dipakai saat melatih model |
| `label_map.json` | Pemetaan id ↔ label dan arti tiap kategori |
| `config.json` | Seed (42), konfigurasi & hyperparameter terpilih, skor val/test, info split, cek kualitas data, versi pustaka |
| `train_vocab.json` | Kosakata data latih, dipakai online untuk mendeteksi input yang tidak dikenali |

## Cara memasang dan menjalankan

Diuji dengan Python 3.13. Pakai versi scikit-learn yang sama (1.10.0) agar `model.joblib` bisa dimuat.

```bash
git clone <URL-REPO-INI>
cd 2313231039_ProjectUAS_NLP
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1. Pakai model yang sudah dilatih (tanpa pelatihan ulang)

Model sudah ada di folder `models/` (berkas biasa, ±180 KB per versi; tidak perlu Git LFS).

```bash
# satu prediksi via CLI
python app/predict_cli.py "drivernya ngebut parah dan ga sopan"

# mode interaktif + umpan balik
python app/predict_cli.py

# aplikasi web lokal
streamlit run app/app_streamlit.py         # buka http://localhost:8501
```

Contoh keluaran:

```
$ python app/predict_cli.py "kode voucher dibilang tidak valid"
  Prediksi   : Promo  (Kode promo, diskon, cashback, voucher promo)
  Confidence : 88.3%
  Top-3      : Promo 88%, Driver 4%, Lainnya 3%
  Kata kunci : kode, voucher, bilang, valid
  Waktu      : 73.21 ms | model v2 | id 6eb1c8baf5be

$ python app/predict_cli.py "   "
  [DITOLAK:kosong] Input kosong. Tuliskan keluhan Anda terlebih dahulu.
```

Memuat model dari Python:

```python
import sys; sys.path.insert(0, "app")
from inference import ComplaintClassifier
clf = ComplaintClassifier("v2")
clf.predict("gk bs bayar pake qris dr kmrn")   # -> {'prediksi': 'Pembayaran', 'confidence': 0.91, ...}
```

### 2. Menjalankan ulang seluruh pipeline (opsional)

```bash
bash run_all.sh
# = python src/offline_train.py --version v1
#   python app/demo_session.py --model v1 --export          (log + umpan balik → feedback_corrections.csv)
#   python src/offline_train.py --version v2 --feedback data/feedback/feedback_corrections.csv
#   python app/demo_session.py --model v2
#   python src/benchmark_and_compare.py
```

Waktu total sekitar 1 menit di CPU biasa. Seed 42 dipakai di semua langkah acak.

## Pipeline offline

1. **Data**: 900 teks, 0 nilai kosong, 24 duplikat persis, distribusi seimbang (150/kelas), tidak ada email/nomor HP. Dataset dibangkitkan dari **120 kalimat dasar** (20/kelas) + variasi prefix/suffix/typo (`uts/create_dataset.py`).
2. **Preprocessing**: sama dengan UTS (case folding, hapus URL/angka/simbol, stopword dasar + Sastrawi, token ≥ 3 huruf, stemming Sastrawi). v2 menambah normalisasi slang dari log demo.
3. **Split**: *group split* per kalimat dasar, 14/3/3 kalimat dasar per kelas → train 655, val 126, test 119; **0 kalimat dasar lintas split**.
4. **Representasi**: TF-IDF di-fit hanya pada train. Dibandingkan: konfigurasi UTS (word 1–2, min_df 2), word 1–2 min_df 1, char_wb 2–5.
5. **Pelatihan**: baseline Multinomial NB; pembanding Linear SVM (terkalibrasi) dan Logistic Regression. 30 kombinasi dipilih lewat macro-F1 validation (`reports/v*/hasil_validasi.csv`).
6. **Evaluasi**: test held-out + data uji baru + slang check (`reports/v*/hasil_evaluasi.csv`, confusion matrix, daftar kesalahan).
7. **Penyimpanan**: lihat tabel berkas model di atas.

## Pipeline online

Input → validasi (kosong, < 5 karakter, > 500 karakter, tanpa huruf, kosong setelah preprocessing) → preprocessing dengan `preprocessing_rules.json` → `tfidf.transform` (tanpa fit ulang) → prediksi + confidence → peringatan jika confidence < 0.45 atau tidak ada kata yang dikenali → log anonim + umpan balik.

Log (`logs/log_demo.csv`) tidak menyimpan identitas: teks di-*masking* (email, nomor HP, angka panjang, plat nomor, @username), ditambah hash SHA-256 12 karakter, model, status, prediksi, dan `response_ms`.

## Siklus umpan balik dan perbaikan (v1 → v2)

1. Sesi demo v1 (25 input, 20 berlabel): akurasi 12/20. Kegagalan utama ada pada slang/singkatan (`apk`, `udh`, `dpt`, `ojol`, `pengemudi`, `lemot`), misalnya *"udh 40 mnt gk dpt driver"* diprediksi **Driver** (seharusnya Order).
2. 8 koreksi pengguna disimpan (`logs/feedback.csv` → `data/feedback/feedback_corrections.csv`).
3. Offline v2: kamus slang dari token yang gagal di log + 8 koreksi ditambahkan ke **train saja**; val/test tetap.
4. Hasil: data uji baru 0.666 → 0.753, slang check 0.655 → 0.892, test held-out stabil (0.752 → 0.747), sesi demo 12/20 → 19/20 (input demo ikut dilatih, jadi angka ini bukan ukuran generalisasi).

Waktu respons (270 request, CPU): rata-rata 14.5 ms, median 0.5 ms, p95 104 ms (`reports/response_time.csv`). Permintaan pertama lebih lambat karena stemming Sastrawi belum ter-cache.

## Versi model

| Tag git | Isi |
|---|---|
| `model-v1` | model awal (aturan UTS) |
| `model-v2` | model setelah umpan balik, **dipakai saat demo** |

## Sumber, lisensi, dan bantuan AI

- Data: dataset sintetis buatan sendiri dari UTS (`uts/create_dataset.py`); data uji baru dan input demo ditulis sendiri. Tidak ada data pribadi.
- Pustaka: scikit-learn (BSD-3), Sastrawi (MIT), pandas, numpy, matplotlib, Streamlit (Apache-2.0).
- Model: dilatih sendiri dari awal, tidak memakai model pretrained.
- Bantuan AI: Claude (Anthropic) dipakai untuk membantu menyusun kode, data uji baru, dan draf laporan. Verifikasi: semua angka di laporan berasal dari berkas di `reports/` dan bisa dibuat ulang dengan `bash run_all.sh`.
