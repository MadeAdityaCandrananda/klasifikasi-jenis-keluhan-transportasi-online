#!/usr/bin/env python3
#Install Dependensi Jalankan perintah berikut : pip install -r requirements.txt
#Jalankan Pipeline Utama : python notebooks/uts_nlp_pipeline.py
"""
UTS NLP - Klasifikasi Jenis Keluhan Pengguna Transportasi Online
Berbahasa Indonesia Menggunakan TF-IDF

Pipeline:
1. Load & explore data
2. Preprocessing
3. Train/Val/Test split (prevent leakage)
4. TF-IDF representation (fit on train only)
5. Save artifacts for UAS
"""

import os
import re
import json
import pickle
import random
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder

# Optional Indonesian stemming
try:
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    SASTRAWI_AVAILABLE = True
except ImportError:
    SASTRAWI_AVAILABLE = False
    print("Sastrawi not available, using basic preprocessing only.")

# ======================
# CONFIG
# ======================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "keluhan_transportasi_online.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# ======================
# 1. LOAD DATA
# ======================
df = pd.read_csv(DATA_PATH)
print("=" * 60)
print("1. DATASET OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")
print("\nLabel distribution:")
print(df["label"].value_counts())
print("\nSample rows:")
print(df[["teks", "label"]].head(5).to_string())

# Quality checks
print("\n--- Quality Checks ---")
print(f"Missing values:\n{df.isnull().sum()}")
print(f"Duplicate texts: {df['teks'].duplicated().sum()}")
print(f"Text length stats:\n{df['panjang_karakter'].describe()}")

# ======================
# 2. PREPROCESSING
# ======================
print("\n" + "=" * 60)
print("2. PREPROCESSING")
print("=" * 60)

# Indonesian stopwords (basic + common)
BASIC_STOPWORDS = set([
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "adalah", "oleh", "atau", "juga", "akan", "sudah", "bisa", "ada", "tidak",
    "ya", "dong", "nih", "banget", "bgt", "sih", "kok", "lah", "pun", "kan",
    "saya", "aku", "kamu", "dia", "mereka", "kami", "kita", "anda",
    "tolong", "mohon", "hai", "pls", "tlg", "frustasi", "kecewa"
])

if SASTRAWI_AVAILABLE:
    stop_factory = StopWordRemoverFactory()
    sastrawi_stopwords = set(stop_factory.get_stop_words())
    STOPWORDS = BASIC_STOPWORDS.union(sastrawi_stopwords)
    stemmer = StemmerFactory().create_stemmer()
else:
    STOPWORDS = BASIC_STOPWORDS
    stemmer = None

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # remove urls, mentions, hashtags
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    # remove numbers and special chars, keep letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_and_filter(text: str) -> list:
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return tokens

def stem_tokens(tokens: list) -> list:
    if stemmer is None:
        return tokens
    return [stemmer.stem(t) for t in tokens]

def preprocess(text: str) -> str:
    cleaned = clean_text(text)
    tokens = tokenize_and_filter(cleaned)
    tokens = stem_tokens(tokens)
    return " ".join(tokens)

# Apply
df["teks_clean"] = df["teks"].apply(preprocess)

# Check empty after preprocess
empty_mask = df["teks_clean"].str.strip() == ""
print(f"Empty after preprocessing: {empty_mask.sum()}")
if empty_mask.sum() > 0:
    df = df[~empty_mask].reset_index(drop=True)
    print(f"Remaining rows: {len(df)}")

# Show before-after examples
print("\n--- 5 Contoh Sebelum & Sesudah Preprocessing ---")
examples_idx = [0, 10, 25, 50, 100]
for i, idx in enumerate(examples_idx, 1):
    print(f"\n{i}. Label: {df.loc[idx, 'label']}")
    print(f"   SEBELUM : {df.loc[idx, 'teks']}")
    print(f"   SESUDAH : {df.loc[idx, 'teks_clean']}")

# Save cleaned data
df.to_csv(ARTIFACT_DIR / "data_cleaned.csv", index=False, encoding="utf-8")
print(f"\nSaved cleaned data to {ARTIFACT_DIR / 'data_cleaned.csv'}")

# ======================
# 3. SPLIT DATA (prevent leakage)
# ======================
print("\n" + "=" * 60)
print("3. DATA SPLIT")
print("=" * 60)

X = df["teks_clean"]
y = df["label"]

# Stratified split: 70% train, 15% val, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1765, random_state=SEED, stratify=y_temp  # ~15% of total
)

print(f"Train : {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
print(f"Val   : {len(X_val)} ({len(X_val)/len(df)*100:.1f}%)")
print(f"Test  : {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")

print("\nLabel distribution per split:")
for name, yy in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
    print(f"\n{name}:")
    print(yy.value_counts().to_string())

# Save splits (indices + data)
split_info = {
    "seed": SEED,
    "train_size": len(X_train),
    "val_size": len(X_val),
    "test_size": len(X_test),
    "label_counts": {
        "train": y_train.value_counts().to_dict(),
        "val": y_val.value_counts().to_dict(),
        "test": y_test.value_counts().to_dict(),
    }
}
with open(ARTIFACT_DIR / "split_info.json", "w") as f:
    json.dump(split_info, f, indent=2)

# Save split dataframes
pd.DataFrame({"teks_clean": X_train, "label": y_train}).to_csv(
    ARTIFACT_DIR / "train.csv", index=False
)
pd.DataFrame({"teks_clean": X_val, "label": y_val}).to_csv(
    ARTIFACT_DIR / "val.csv", index=False
)
pd.DataFrame({"teks_clean": X_test, "label": y_test}).to_csv(
    ARTIFACT_DIR / "test.csv", index=False
)
print("\nSaved train/val/test CSV.")

# ======================
# 4. TF-IDF REPRESENTATION
# ======================
print("\n" + "=" * 60)
print("4. TF-IDF REPRESENTATION")
print("=" * 60)

# Fit ONLY on train
tfidf = TfidfVectorizer(
    max_features=3000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True,
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_val_tfidf = tfidf.transform(X_val)
X_test_tfidf = tfidf.transform(X_test)

print(f"Vocabulary size : {len(tfidf.vocabulary_)}")
print(f"Train matrix    : {X_train_tfidf.shape}")
print(f"Val matrix      : {X_val_tfidf.shape}")
print(f"Test matrix     : {X_test_tfidf.shape}")
print(f"Non-zero (train): {X_train_tfidf.nnz}")

# Sample features
feature_names = tfidf.get_feature_names_out()
print(f"\nSample features (first 20): {list(feature_names[:20])}")
print(f"Sample features (last 10) : {list(feature_names[-10:])}")

# Label encoder
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_val_enc = le.transform(y_val)
y_test_enc = le.transform(y_test)
print(f"\nClasses: {list(le.classes_)}")

# Save TF-IDF & encoder
with open(ARTIFACT_DIR / "tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)
with open(ARTIFACT_DIR / "label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# Save sparse matrices
from scipy import sparse
sparse.save_npz(ARTIFACT_DIR / "X_train_tfidf.npz", X_train_tfidf)
sparse.save_npz(ARTIFACT_DIR / "X_val_tfidf.npz", X_val_tfidf)
sparse.save_npz(ARTIFACT_DIR / "X_test_tfidf.npz", X_test_tfidf)
np.save(ARTIFACT_DIR / "y_train.npy", y_train_enc)
np.save(ARTIFACT_DIR / "y_val.npy", y_val_enc)
np.save(ARTIFACT_DIR / "y_test.npy", y_test_enc)

print("\nSaved TF-IDF artifacts (pkl + npz + npy).")

# ======================
# 5. SUMMARY FOR REPORT
# ======================
print("\n" + "=" * 60)
print("5. SUMMARY (siap untuk laporan)")
print("=" * 60)
print(f"""
Dataset asli          : {len(pd.read_csv(DATA_PATH))} dokumen
Setelah cleaning      : {len(df)} dokumen
Bahasa                : Indonesia
Label (6 kelas)       : {list(le.classes_)}
Split (seed={SEED})   : Train {len(X_train)} | Val {len(X_val)} | Test {len(X_test)}
TF-IDF max_features   : 3000
ngram_range           : (1, 2)
min_df / max_df       : 2 / 0.95
Train matrix shape    : {X_train_tfidf.shape}
Vocab size            : {len(tfidf.vocabulary_)}

Artefak tersimpan di  : {ARTIFACT_DIR}
- data_cleaned.csv
- train.csv / val.csv / test.csv
- tfidf_vectorizer.pkl
- label_encoder.pkl
- X_*_tfidf.npz , y_*.npy
- split_info.json
""")

print("Pipeline UTS selesai. Siap dilanjutkan ke modeling di UAS.")
