#!/usr/bin/env python3
"""Mengukur waktu respons pipeline online dan membandingkan model v1 (sebelum) vs v2 (sesudah umpan balik)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE / "app"))
from inference import ComplaintClassifier  # noqa: E402

REP = BASE / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 1. Waktu respons (90 input data uji baru x 3 putaran, tanpa menulis log) -----------------------
texts = pd.read_csv(BASE / "data/new_test/data_uji_baru.csv").teks.tolist()
rt = []
for v in ("v1", "v2"):
    clf = ComplaintClassifier(v)
    clf.predict("pemanasan", log=False)
    ms = [clf.predict(t, log=False)["response_ms"] for _ in range(3) for t in texts]
    rt.append({"model": v, "n_request": len(ms), "mean_ms": round(np.mean(ms), 2),
               "median_ms": round(np.median(ms), 2), "p95_ms": round(np.percentile(ms, 95), 2),
               "max_ms": round(np.max(ms), 2)})
rt = pd.DataFrame(rt)
rt.to_csv(REP / "response_time.csv", index=False)
print(rt.to_string(index=False))

# 2. Sebelum vs sesudah -------------------------------------------------------------------------
rows = []
for v in ("v1", "v2"):
    ev = pd.read_csv(REP / v / "hasil_evaluasi.csv")
    sel = ev[ev.terpilih == True]  # noqa: E712
    for _, r in sel.iterrows():
        rows.append({"model": v, "set": r.set, "macro_f1": r.macro_f1, "accuracy": r.accuracy})
    demo = pd.read_csv(REP / v / "demo_session_result.csv", keep_default_na=False)
    lab = demo[demo.label_user != ""]
    rows.append({"model": v, "set": "sesi_demo_umpan_balik*", "macro_f1": np.nan,
                 "accuracy": round((lab.benar.astype(str) == "True").mean(), 4)})
ba = pd.DataFrame(rows)
piv = ba.pivot(index="set", columns="model", values=["macro_f1", "accuracy"])
piv.to_csv(REP / "before_after.csv")
print(piv)

sets = ["test_heldout", "data_uji_baru", "slang_check"]
v1 = [ba[(ba.model == "v1") & (ba.set == s)].macro_f1.item() for s in sets]
v2 = [ba[(ba.model == "v2") & (ba.set == s)].macro_f1.item() for s in sets]
x = np.arange(len(sets))
fig, ax = plt.subplots(figsize=(6.5, 3.6))
b1 = ax.bar(x - 0.18, v1, 0.36, label="v1 (sebelum)", color="#9db4d6")
b2 = ax.bar(x + 0.18, v2, 0.36, label="v2 (sesudah umpan balik)", color="#2f5d9e")
ax.bar_label(b1, fmt="%.3f", fontsize=8)
ax.bar_label(b2, fmt="%.3f", fontsize=8)
ax.set_xticks(x, ["Test held-out\n(119)", "Data uji baru\n(90)", "Slang check\n(18)"])
ax.set_ylabel("Macro-F1")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "before_after_v1_v2.png", dpi=160)
plt.close(fig)

# 3. Perbandingan model pada validation & test (v1) --------------------------------------------
ev = pd.read_csv(REP / "v1" / "hasil_evaluasi.csv")
ev = ev[ev.set != "test_split_acak_UTS(bocor)"]
names = {"baseline": "NB + TF-IDF UTS\n(baseline)", "best_MultinomialNB": "NB terbaik",
         "best_LinearSVM": "Linear SVM", "best_LogisticRegression": "Logistic Reg."}
order = list(names)
fig, ax = plt.subplots(figsize=(6.8, 3.6))
w = 0.2
for i, s in enumerate(["val", "test_heldout", "data_uji_baru"]):
    if s == "val":
        vals = [ev[ev.kandidat == k].val_macro_f1.iloc[0] for k in order]
    else:
        vals = [ev[(ev.kandidat == k) & (ev.set == s)].macro_f1.item() for k in order]
    b = ax.bar(np.arange(4) + (i - 1) * w, vals, w,
               label={"val": "Validation", "test_heldout": "Test held-out",
                      "data_uji_baru": "Data uji baru"}[s],
               color=["#c9d6ea", "#6f8fbf", "#2f5d9e"][i])
    ax.bar_label(b, fmt="%.2f", fontsize=7)
ax.set_xticks(np.arange(4), [names[k] for k in order], fontsize=8)
ax.set_ylabel("Macro-F1")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "perbandingan_model_v1.png", dpi=160)
plt.close(fig)
print("Grafik disimpan di", FIG)
