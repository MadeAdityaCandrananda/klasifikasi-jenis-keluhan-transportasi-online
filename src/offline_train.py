#!/usr/bin/env python3
"""
PIPELINE OFFLINE - Klasifikasi Jenis Keluhan Transportasi Online (lanjutan UTS)

Tahap:
 1. Masalah & data      : cek kosong, duplikat, near-duplicate, distribusi, privasi
 2. Preprocessing       : aturan UTS (v1) atau UTS + normalisasi slang (v2)
 3. Split               : group split per kalimat dasar (mencegah teks serupa lintas split)
 4. Representasi        : TF-IDF di-fit HANYA pada train
 5. Pelatihan           : baseline (Multinomial NB) + pembanding (Linear SVM, Logistic Regression),
                          konfigurasi dipilih lewat macro-F1 validation
 6. Evaluasi            : test held-out + data uji baru + slang check, confusion matrix, kesalahan
 7. Penyimpanan         : model.joblib, preprocessing_rules.json, label_map.json, config.json

Contoh:
  python src/offline_train.py --version v1
  python src/offline_train.py --version v2 --feedback data/feedback/feedback_corrections.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from preprocessing import (DEFAULT_RULES_V1, DEFAULT_RULES_V2, Preprocessor,  # noqa: E402
                           near_duplicate_key)

SEED = 42
LABELS = ["Aplikasi", "Driver", "Lainnya", "Order", "Pembayaran", "Promo"]  # urutan = LabelEncoder UTS

RAW = BASE / "data" / "raw" / "keluhan_transportasi_online.csv"
NEW_TEST = BASE / "data" / "new_test" / "data_uji_baru.csv"
SLANG_TEST = BASE / "data" / "new_test" / "slang_check.csv"

# Konfigurasi fitur yang dibandingkan (F_UTS = konfigurasi TF-IDF dari UTS)
FEATURES = {
    "F_UTS_word12": dict(analyzer="word", ngram_range=(1, 2), min_df=2, max_df=0.95,
                         max_features=3000, sublinear_tf=True),
    "F_word12_mindf1": dict(analyzer="word", ngram_range=(1, 2), min_df=1, max_df=0.95,
                            sublinear_tf=True),
    "F_char_wb25": dict(analyzer="char_wb", ngram_range=(2, 5), min_df=2, max_df=0.95,
                        sublinear_tf=True),
}
MODELS = {
    "MultinomialNB": [dict(alpha=a) for a in (0.1, 0.3, 1.0)],
    "LinearSVM": [dict(C=c) for c in (0.1, 0.5, 1.0, 5.0)],
    "LogisticRegression": [dict(C=c) for c in (1.0, 10.0, 50.0)],
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)


def make_clf(family, params):
    if family == "MultinomialNB":
        return MultinomialNB(**params)
    if family == "LinearSVM":
        # dibungkus kalibrasi agar tahap online bisa menampilkan confidence (probabilitas)
        return CalibratedClassifierCV(LinearSVC(random_state=SEED, **params), cv=5, method="sigmoid")
    if family == "LogisticRegression":
        return LogisticRegression(max_iter=5000, random_state=SEED, **params)
    raise ValueError(family)


def make_pipeline(feat_name, family, params):
    return Pipeline([("tfidf", TfidfVectorizer(**FEATURES[feat_name])),
                     ("clf", make_clf(family, params))])


def file_md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
def quality_checks(df: pd.DataFrame) -> dict:
    email = df.teks.str.contains(r"[\w.]+@[\w.]+", regex=True).sum()
    phone = df.teks.str.contains(r"(?:\+62|08)\d{7,}", regex=True).sum()
    return {
        "n_rows": int(len(df)),
        "missing_per_column": {k: int(v) for k, v in df.isnull().sum().items()},
        "exact_duplicate_texts": int(df.teks.duplicated().sum()),
        "near_duplicate_groups": int(df.group.nunique()),
        "rows_per_group_min_median_max": [int(df.group.value_counts().min()),
                                          float(df.group.value_counts().median()),
                                          int(df.group.value_counts().max())],
        "label_distribution": {k: int(v) for k, v in df.label.value_counts().items()},
        "groups_per_label": {k: int(v) for k, v in df.groupby("label").group.nunique().items()},
        "text_length_chars": {k: round(float(v), 1) for k, v in df.teks.str.len().describe().items()},
        "privacy_email_found": int(email),
        "privacy_phone_found": int(phone),
        "privacy_note": "Kolom id/aplikasi/tanggal tidak dipakai sebagai fitur; teks tidak memuat nama/email/nomor HP.",
    }


def group_split(df: pd.DataFrame, n_val=3, n_test=3, seed=SEED):
    """Per label: kalimat dasar (grup) diacak lalu dibagi train/val/test -> grup tidak pernah lintas split."""
    rng = np.random.RandomState(seed)
    assign = {}
    for lab in sorted(df.label.unique()):
        groups = sorted(df.loc[df.label == lab, "group"].unique())
        rng.shuffle(groups)
        for g in groups[:n_test]:
            assign[g] = "test"
        for g in groups[n_test:n_test + n_val]:
            assign[g] = "val"
        for g in groups[n_test + n_val:]:
            assign[g] = "train"
    return df.group.map(assign)


def uts_leakage_evidence(df: pd.DataFrame) -> dict:
    """Mengulang split acak UTS (seed 42) dan menghitung berapa teks test yang kalimat dasarnya ada di train."""
    idx = np.arange(len(df))
    tmp, te = train_test_split(idx, test_size=0.15, random_state=SEED, stratify=df.label)
    tr, va = train_test_split(tmp, test_size=0.1765, random_state=SEED, stratify=df.label.iloc[tmp])
    train_groups = set(df.group.iloc[tr])
    test_in_train = float(np.mean([g in train_groups for g in df.group.iloc[te]]))
    exact_train = set(df.teks.iloc[tr])
    exact_in_train = float(np.mean([t in exact_train for t in df.teks.iloc[te]]))
    return {"uts_test_rows": int(len(te)),
            "uts_test_rows_whose_base_sentence_in_train": round(test_in_train, 4),
            "uts_test_rows_exact_duplicate_in_train": round(exact_in_train, 4),
            "indices": (tr, va, te)}


def evaluate(pipe, X, y, name, outdir: Path, version: str, plot=True):
    pred = pipe.predict(X)
    proba = pipe.predict_proba(X)
    res = {"set": name, "n": int(len(y)),
           "macro_f1": round(f1_score(y, pred, average="macro", labels=LABELS, zero_division=0), 4),
           "accuracy": round(accuracy_score(y, pred), 4)}
    rep = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    for lab in LABELS:
        res[f"f1_{lab}"] = round(rep[lab]["f1-score"], 4)
    if plot:
        cm = confusion_matrix(y, pred, labels=LABELS)
        pd.DataFrame(cm, index=[f"true_{l}" for l in LABELS],
                     columns=[f"pred_{l}" for l in LABELS]).to_csv(outdir / f"confusion_matrix_{name}.csv")
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False,
                                                               xticks_rotation=35)
        ax.set_title(f"Confusion matrix {version} - {name}\nmacro-F1={res['macro_f1']:.3f}")
        fig.tight_layout()
        fig.savefig(outdir / f"confusion_matrix_{name}.png", dpi=150)
        plt.close(fig)
    classes = list(pipe.classes_)
    order = np.argsort(-proba, axis=1)
    errs = []
    for i in range(len(y)):
        if pred[i] != y[i]:
            errs.append({"set": name, "teks_asli": X.index[i] if False else None,
                         "label_benar": y[i], "prediksi": pred[i],
                         "conf_prediksi": round(float(proba[i, order[i, 0]]), 3),
                         "kandidat_ke2": classes[order[i, 1]],
                         "conf_ke2": round(float(proba[i, order[i, 1]]), 3),
                         "pos": i})
    return res, errs, pred, proba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    ap.add_argument("--feedback", default=None, help="CSV koreksi user (teks,label) untuk ditambah ke TRAIN")
    args = ap.parse_args()
    set_seed()
    t0 = time.time()
    version = args.version
    rules = DEFAULT_RULES_V1 if version == "v1" else DEFAULT_RULES_V2
    pre = Preprocessor(rules)

    model_dir = BASE / "models" / version
    rep_dir = BASE / "reports" / version
    model_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (BASE / "data" / "processed").mkdir(parents=True, exist_ok=True)

    # 1. DATA ---------------------------------------------------------------
    df = pd.read_csv(RAW)
    df["group"] = df.teks.map(near_duplicate_key)
    qc = quality_checks(df)
    print("[1] Data:", qc["n_rows"], "baris |", qc["near_duplicate_groups"], "kalimat dasar |",
          "duplikat persis:", qc["exact_duplicate_texts"])

    # 2. PREPROCESSING ------------------------------------------------------
    df["teks_clean"] = pre.transform(df.teks)
    n_empty = int((df.teks_clean.str.strip() == "").sum())
    qc["empty_after_preprocessing"] = n_empty
    df = df[df.teks_clean.str.strip() != ""].reset_index(drop=True)

    # 3. SPLIT --------------------------------------------------------------
    df["split"] = group_split(df)
    leak = uts_leakage_evidence(df)
    uts_idx = leak.pop("indices")
    cross = {s: set(df.group[df.split == s]) for s in ("train", "val", "test")}
    split_info = {
        "seed": SEED, "method": "group split per label: 14/3/3 kalimat dasar (train/val/test)",
        "sizes": {s: int((df.split == s).sum()) for s in ("train", "val", "test")},
        "label_counts": {s: {k: int(v) for k, v in df.label[df.split == s].value_counts().items()}
                         for s in ("train", "val", "test")},
        "groups_shared_train_val": len(cross["train"] & cross["val"]),
        "groups_shared_train_test": len(cross["train"] & cross["test"]),
        "groups_shared_val_test": len(cross["val"] & cross["test"]),
        "uts_random_split_leakage": leak,
    }
    df[["id", "teks", "teks_clean", "label", "group", "split"]].to_csv(
        BASE / "data" / "processed" / f"data_bersih_{version}.csv", index=False)
    print("[3] Split:", split_info["sizes"], "| grup lintas split:",
          split_info["groups_shared_train_test"], "| kebocoran split UTS:",
          leak["uts_test_rows_whose_base_sentence_in_train"])

    train = df[df.split == "train"]
    val = df[df.split == "val"]
    test = df[df.split == "test"]
    X_tr, y_tr = train.teks_clean.tolist(), train.label.to_numpy(dtype=object)
    feedback_n = 0
    if args.feedback:
        fb = pd.read_csv(BASE / args.feedback if not Path(args.feedback).is_absolute() else args.feedback)
        fb = fb[fb.label.isin(LABELS)]
        feedback_n = len(fb)
        X_tr = X_tr + pre.transform(fb.teks)
        y_tr = np.concatenate([y_tr, fb.label.to_numpy(dtype=object)])
        print(f"    + {feedback_n} data koreksi umpan balik ditambahkan ke TRAIN")
    X_va, y_va = val.teks_clean.tolist(), val.label.to_numpy(dtype=object)

    # 4-5. REPRESENTASI + PELATIHAN, pemilihan lewat VALIDATION --------------
    rows = []
    for feat in FEATURES:
        for fam, grid in MODELS.items():
            for params in grid:
                set_seed()
                p = make_pipeline(feat, fam, params).fit(X_tr, y_tr)  # TF-IDF fit hanya di train
                pv = p.predict(X_va)
                rows.append({"fitur": feat, "model": fam, "params": json.dumps(params),
                             "val_macro_f1": round(f1_score(y_va, pv, average="macro"), 4),
                             "val_accuracy": round(accuracy_score(y_va, pv), 4)})
    val_df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    val_df.to_csv(rep_dir / "hasil_validasi.csv", index=False)
    baseline_row = val_df[(val_df.model == "MultinomialNB") & (val_df.fitur == "F_UTS_word12")].iloc[0]
    best_per_family = val_df.groupby("model", sort=False).head(1)
    best = val_df.iloc[0]
    print("[5] Baseline (NB + TF-IDF UTS) val macro-F1:", baseline_row.val_macro_f1)
    print("    Terbaik per model:\n", best_per_family.to_string(index=False))

    # 6. EVALUASI TEST -------------------------------------------------------
    new_test = pd.read_csv(NEW_TEST)
    slang = pd.read_csv(SLANG_TEST)
    eval_sets = {
        "test_heldout": (test.teks_clean.tolist(), test.label.to_numpy(dtype=object), test.teks.tolist()),
        "data_uji_baru": (pre.transform(new_test.teks), new_test.label.to_numpy(dtype=object), new_test.teks.tolist()),
        "slang_check": (pre.transform(slang.teks), slang.label.to_numpy(dtype=object), slang.teks.tolist()),
    }
    compare = []
    candidates = [("baseline", baseline_row)] + [(f"best_{r.model}", r) for _, r in best_per_family.iterrows()]
    final_pipe, all_errs = None, []
    for tag, r in candidates:
        set_seed()
        p = make_pipeline(r.fitur, r.model, json.loads(r.params)).fit(X_tr, y_tr)
        is_final = (r.fitur == best.fitur and r.model == best.model and r.params == best.params
                    and tag != "baseline")
        for sname, (X, y, raw) in eval_sets.items():
            res, errs, _, _ = evaluate(p, X, y, sname, rep_dir, version, plot=is_final)
            res.update({"kandidat": tag, "fitur": r.fitur, "model": r.model, "params": r.params,
                        "val_macro_f1": r.val_macro_f1, "terpilih": is_final})
            compare.append(res)
            if is_final:
                for e in errs:
                    e["teks_asli"] = raw[e["pos"]]
                    e["teks_clean"] = X[e["pos"]]
                all_errs.extend(errs)
        if is_final:
            final_pipe = p
    # UTS random split (bukti kebocoran): konfigurasi terpilih dilatih & diuji pada split acak UTS
    tr_i, _, te_i = uts_idx
    p_uts = make_pipeline(best.fitur, best.model, json.loads(best.params)).fit(
        df.teks_clean.iloc[tr_i].tolist(), df.label.iloc[tr_i].to_numpy(dtype=object))
    f1_uts = f1_score(df.label.iloc[te_i].to_numpy(dtype=object), p_uts.predict(df.teks_clean.iloc[te_i].tolist()),
                      average="macro")
    compare.append({"set": "test_split_acak_UTS(bocor)", "n": int(len(te_i)),
                    "macro_f1": round(f1_uts, 4), "kandidat": "terpilih_pada_split_UTS",
                    "fitur": best.fitur, "model": best.model, "params": best.params, "terpilih": False})
    cmp_df = pd.DataFrame(compare)
    cmp_df.to_csv(rep_dir / "hasil_evaluasi.csv", index=False)
    err_df = pd.DataFrame(all_errs).drop(columns=["pos"])
    err_df.to_csv(rep_dir / "kesalahan_model_terpilih.csv", index=False)
    print("[6] Evaluasi:\n", cmp_df[["kandidat", "set", "macro_f1", "accuracy"]].to_string(index=False))

    # classification report lengkap model terpilih
    with open(rep_dir / "classification_report.txt", "w") as f:
        for sname, (X, y, _) in eval_sets.items():
            f.write(f"===== {version} | {sname} =====\n")
            f.write(classification_report(y, final_pipe.predict(X), labels=LABELS, digits=4,
                                          zero_division=0))
            f.write("\n")

    # 7. SIMPAN ARTEFAK ------------------------------------------------------
    joblib.dump(final_pipe, model_dir / "model.joblib")
    with open(model_dir / "preprocessing_rules.json", "w") as f:
        json.dump(rules, f, indent=2, ensure_ascii=False)
    vocab = sorted(set(" ".join(X_tr).split()))
    with open(model_dir / "train_vocab.json", "w") as f:  # untuk cek "kata tidak dikenali" di online
        json.dump(vocab, f, ensure_ascii=False)
    with open(model_dir / "label_map.json", "w") as f:
        json.dump({"id2label": {i: l for i, l in enumerate(final_pipe.classes_)},
                   "label2id": {l: i for i, l in enumerate(final_pipe.classes_)},
                   "deskripsi": {
                       "Driver": "Keluhan perilaku/kinerja driver",
                       "Aplikasi": "Bug, crash, error UI/UX aplikasi",
                       "Pembayaran": "Saldo, charge, refund, metode bayar",
                       "Order": "Cancel, lama dapat driver, tracking, sistem order",
                       "Promo": "Kode promo, diskon, cashback, voucher promo",
                       "Lainnya": "CS, privasi, kebijakan, lainnya"}}, f, indent=2, ensure_ascii=False)
    final_test = cmp_df[(cmp_df.terpilih == True)].set_index("set")["macro_f1"].to_dict()  # noqa: E712
    config = {
        "model_version": version,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "task": "klasifikasi multi-kelas jenis keluhan transportasi online (6 kelas)",
        "selected": {"fitur": best.fitur, "tfidf_params": {k: (list(v) if isinstance(v, tuple) else v)
                                                           for k, v in FEATURES[best.fitur].items()},
                     "model": best.model, "params": json.loads(best.params),
                     "val_macro_f1": float(best.val_macro_f1)},
        "selection_rule": "macro-F1 tertinggi pada validation (test tidak dipakai untuk memilih)",
        "test_macro_f1": final_test,
        "low_confidence_threshold": 0.45,
        "train_size": int(len(y_tr)), "feedback_rows_added": int(feedback_n),
        "data_md5": {"raw": file_md5(RAW), "data_uji_baru": file_md5(NEW_TEST)},
        "split_info": split_info,
        "data_quality": qc,
        "libraries": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                      "pandas": pd.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    print(f"[7] Artefak disimpan di {model_dir} (total {config['runtime_seconds']} detik)")


if __name__ == "__main__":
    main()
