#!/usr/bin/env python3
"""
Menjalankan sesi demo pada pipeline online: setiap input diprediksi dan dicatat ke log anonim,
lalu koreksi pengguna (kolom label_user) disimpan sebagai umpan balik.
Koreksi untuk prediksi yang SALAH diekspor ke data/feedback/feedback_corrections.csv
untuk dipakai pada pelatihan ulang offline (model versi berikutnya).

  python app/demo_session.py --model v1
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import BASE, ComplaintClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="v1")
    ap.add_argument("--inputs", default=str(BASE / "data/feedback/demo_session_inputs.csv"))
    ap.add_argument("--export", action="store_true", help="ekspor koreksi untuk retraining")
    a = ap.parse_args()
    clf = ComplaintClassifier(a.model)
    df = pd.read_csv(a.inputs, keep_default_na=False)
    rows, corrections = [], []
    for _, r in df.iterrows():
        out = clf.predict(r.teks)
        pred = out.get("prediksi", "")
        if pred and r.label_user:
            clf.feedback(out["request_id"], r.teks, pred, r.label_user)
            if pred != r.label_user:
                corrections.append({"teks": r.teks, "label": r.label_user, "prediksi_lama": pred,
                                    "sumber": f"feedback_{a.model}"})
        rows.append({"id": r.id, "teks": r.teks, "label_user": r.label_user, "status": out["status"],
                     "prediksi": pred, "confidence": round(out.get("confidence", 0), 3),
                     "benar": (pred == r.label_user) if r.label_user else "",
                     "response_ms": out["response_ms"], "pesan": out.get("pesan", "")})
    res = pd.DataFrame(rows)
    out_dir = BASE / "reports" / a.model
    out_dir.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_dir / "demo_session_result.csv", index=False)
    lab = res[res.label_user != ""]
    print(res[["id", "status", "prediksi", "label_user", "confidence"]].to_string(index=False))
    print(f"\nAkurasi pada input berlabel: {(lab.benar == True).mean():.2%} "  # noqa: E712
          f"({(lab.benar == True).sum()}/{len(lab)})")
    if a.export:
        p = BASE / "data/feedback/feedback_corrections.csv"
        pd.DataFrame(corrections).to_csv(p, index=False)
        print(f"{len(corrections)} koreksi diekspor ke {p}")


if __name__ == "__main__":
    main()
