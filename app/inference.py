"""
PIPELINE ONLINE - memuat artefak offline dan melayani input baru.

- Memuat models/<versi>/model.joblib + preprocessing_rules.json + label_map.json + config.json
- Validasi input (kosong, terlalu pendek/panjang, bukan teks, kosong setelah preprocessing)
- Preprocessing & TF-IDF yang SAMA dengan offline (hanya transform, tidak ada fit ulang)
- Prediksi + confidence + top-3 + kata yang paling berpengaruh
- Log anonim (logs/log_demo.csv) dan umpan balik/koreksi (logs/feedback.csv)
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "src"))
from preprocessing import Preprocessor  # noqa: E402

LOG_DIR = BASE / "logs"
LOG_FILE = LOG_DIR / "log_demo.csv"
FEEDBACK_FILE = LOG_DIR / "feedback.csv"
LOG_FIELDS = ["waktu", "request_id", "model_version", "input_hash", "panjang_input",
              "teks_anonim", "status", "prediksi", "confidence", "top3", "response_ms"]
FB_FIELDS = ["waktu", "request_id", "model_version", "teks_anonim", "prediksi", "label_koreksi",
             "benar"]

MIN_CHARS, MAX_CHARS = 5, 500


def anonymize(text: str) -> str:
    """Masking data sensitif sebelum disimpan ke log."""
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<EMAIL>", text)
    t = re.sub(r"(?:\+62|62|0)8\d{7,11}", "<NO_HP>", t)
    t = re.sub(r"\b\d{6,}\b", "<ANGKA>", t)
    t = re.sub(r"\b[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}\b", "<PLAT>", t)
    t = re.sub(r"@\w+", "<USER>", t)
    return t


class ComplaintClassifier:
    def __init__(self, version: str = "v2"):
        d = BASE / "models" / version
        if not (d / "model.joblib").exists():
            raise FileNotFoundError(f"Model {version} tidak ditemukan di {d}")
        self.version = version
        self.pipe = joblib.load(d / "model.joblib")
        self.rules = json.loads((d / "preprocessing_rules.json").read_text())
        self.label_map = json.loads((d / "label_map.json").read_text())
        self.config = json.loads((d / "config.json").read_text())
        self.pre = Preprocessor(self.rules)
        self.threshold = float(self.config.get("low_confidence_threshold", 0.45))
        self.vocab = set(json.loads((d / "train_vocab.json").read_text()))  # kata-kata di data latih

    # ------------------------------------------------------------------
    def validate(self, text) -> tuple[bool, str, str]:
        if text is None or not isinstance(text, str) or text.strip() == "":
            return False, "kosong", "Input kosong. Tuliskan keluhan Anda terlebih dahulu."
        t = text.strip()
        if len(t) < MIN_CHARS:
            return False, "terlalu_pendek", f"Input terlalu pendek (minimal {MIN_CHARS} karakter)."
        if len(t) > MAX_CHARS:
            return False, "terlalu_panjang", f"Input terlalu panjang (maksimal {MAX_CHARS} karakter)."
        if not re.search(r"[A-Za-z]{2,}", t):
            return False, "bukan_teks", "Input tidak berisi kata. Gunakan kalimat berbahasa Indonesia."
        clean = self.pre(t)
        if clean == "":
            return False, "kosong_setelah_preprocessing", (
                "Input hanya berisi kata umum/stopword sehingga tidak dapat diklasifikasi. "
                "Jelaskan masalahnya lebih spesifik.")
        return True, "ok", clean

    def predict(self, text, log: bool = True) -> dict:
        t0 = time.perf_counter()
        rid = uuid.uuid4().hex[:12]
        ok, status, info = self.validate(text)
        out = {"request_id": rid, "model_version": self.version, "status": status}
        if ok:
            clean = info
            X = self.pipe.named_steps["tfidf"].transform([clean])  # transform saja, TANPA fit
            known = sum(w in self.vocab for w in clean.split())
            proba = self.pipe.named_steps["clf"].predict_proba(X)[0]
            classes = list(self.pipe.classes_)
            order = np.argsort(-proba)
            out.update({
                "teks_preprocessed": clean,
                "prediksi": classes[order[0]],
                "confidence": float(proba[order[0]]),
                "top3": [(classes[i], round(float(proba[i]), 3)) for i in order[:3]],
                "deskripsi": self.label_map["deskripsi"].get(classes[order[0]], ""),
                "kata_dikenali": [w for w in clean.split() if w in self.vocab],
            })
            if known == 0:
                out["status"] = "tidak_dikenali"
                out["pesan"] = ("Tidak ada kata yang dikenali model. Hasil tidak dapat dipercaya; "
                                "kemungkinan bukan keluhan transportasi online.")
            elif out["confidence"] < self.threshold:
                out["status"] = "confidence_rendah"
                out["pesan"] = (f"Model kurang yakin (confidence < {self.threshold:.2f}). "
                                f"Kemungkinan: {out['top3'][0][0]} atau {out['top3'][1][0]}.")
        else:
            out["pesan"] = info
        out["response_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        if log:
            self._log(text if isinstance(text, str) else "", out)
        return out

    # ------------------------------------------------------------------
    def _log(self, text: str, out: dict):
        LOG_DIR.mkdir(exist_ok=True)
        new = not LOG_FILE.exists()
        with open(LOG_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
            if new:
                w.writeheader()
            w.writerow({
                "waktu": datetime.now().isoformat(timespec="seconds"),
                "request_id": out["request_id"], "model_version": self.version,
                "input_hash": hashlib.sha256(text.encode()).hexdigest()[:12],
                "panjang_input": len(text), "teks_anonim": anonymize(text.strip()),
                "status": out["status"], "prediksi": out.get("prediksi", ""),
                "confidence": round(out.get("confidence", 0.0), 4) if "confidence" in out else "",
                "top3": json.dumps(out.get("top3", [])), "response_ms": out["response_ms"],
            })

    def feedback(self, request_id: str, text: str, prediksi: str, label_koreksi: str):
        LOG_DIR.mkdir(exist_ok=True)
        new = not FEEDBACK_FILE.exists()
        with open(FEEDBACK_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FB_FIELDS)
            if new:
                w.writeheader()
            w.writerow({"waktu": datetime.now().isoformat(timespec="seconds"),
                        "request_id": request_id, "model_version": self.version,
                        "teks_anonim": anonymize(text.strip()), "prediksi": prediksi,
                        "label_koreksi": label_koreksi, "benar": prediksi == label_koreksi})
