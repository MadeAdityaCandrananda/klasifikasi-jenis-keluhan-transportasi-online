#!/usr/bin/env python3
"""
Aplikasi online versi CLI.

  python app/predict_cli.py "driver nya ngebut parah"            # satu prediksi
  python app/predict_cli.py --model v1 "aplikasi error terus"     # pilih versi model
  python app/predict_cli.py                                       # mode interaktif (+ umpan balik)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import ComplaintClassifier  # noqa: E402


def show(r):
    if "prediksi" not in r:
        print(f"  [DITOLAK:{r['status']}] {r['pesan']}  ({r['response_ms']} ms)")
        return
    print(f"  Prediksi   : {r['prediksi']}  ({r['deskripsi']})")
    print(f"  Confidence : {r['confidence']:.1%}")
    print("  Top-3      : " + ", ".join(f"{l} {p:.0%}" for l, p in r["top3"]))
    print(f"  Kata kunci : {', '.join(r['kata_dikenali']) or '-'}")
    if r.get("pesan"):
        print(f"  PERINGATAN : {r['pesan']}")
    print(f"  Waktu      : {r['response_ms']} ms | model {r['model_version']} | id {r['request_id']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teks", nargs="*")
    ap.add_argument("--model", default="v2")
    ap.add_argument("--no-log", action="store_true")
    a = ap.parse_args()
    clf = ComplaintClassifier(a.model)
    if a.teks:
        show(clf.predict(" ".join(a.teks), log=not a.no_log))
        return
    labels = list(clf.pipe.classes_)
    print(f"Model {a.model} dimuat. Ketik keluhan (Enter kosong 2x / 'q' untuk keluar).")
    while True:
        t = input("\nKeluhan> ")
        if t.strip().lower() == "q":
            break
        r = clf.predict(t)
        show(r)
        if "prediksi" in r:
            fb = input(f"  Benar? [y/n] (n -> pilih label {labels}): ").strip().lower()
            if fb == "n":
                lab = input("  Label yang benar: ").strip()
                if lab in labels:
                    clf.feedback(r["request_id"], t, r["prediksi"], lab)
                    print("  Terima kasih, koreksi disimpan di logs/feedback.csv")
            elif fb == "y":
                clf.feedback(r["request_id"], t, r["prediksi"], r["prediksi"])


if __name__ == "__main__":
    main()
