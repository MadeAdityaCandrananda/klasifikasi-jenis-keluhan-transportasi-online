#!/usr/bin/env python3
"""Gambar confusion matrix berdampingan (test held-out & data uji baru) untuk laporan."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

BASE = Path(__file__).resolve().parent.parent
v = sys.argv[1] if len(sys.argv) > 1 else "v2"
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, s, title in zip(axes, ["test_heldout", "data_uji_baru"], ["Test held-out (119)", "Data uji baru (90)"]):
    cm = pd.read_csv(BASE / f"reports/{v}/confusion_matrix_{s}.csv", index_col=0)
    labels = [c.replace("pred_", "") for c in cm.columns]
    ConfusionMatrixDisplay(cm.values, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False,
                                                                  xticks_rotation=35)
    ax.set_title(f"{title} - model {v}", fontsize=10)
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Label benar")
fig.tight_layout()
fig.savefig(BASE / f"reports/figures/cm_{v}_pair.png", dpi=160)
