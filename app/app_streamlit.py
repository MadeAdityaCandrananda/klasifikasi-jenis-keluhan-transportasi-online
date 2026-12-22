"""
Aplikasi online (Streamlit) - Klasifikasi Jenis Keluhan Transportasi Online

Jalankan:  streamlit run app/app_streamlit.py
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import FEEDBACK_FILE, LOG_FILE, ComplaintClassifier  # noqa: E402

st.set_page_config(page_title="Klasifikasi Keluhan Transportasi Online", page_icon="🛵")


@st.cache_resource
def load(version):
    return ComplaintClassifier(version)


st.sidebar.header("Model")
version = st.sidebar.selectbox("Versi model", ["v2", "v1"], index=0)
clf = load(version)
cfg = clf.config
st.sidebar.write(f"**{cfg['selected']['model']}** + {cfg['selected']['fitur']}")
st.sidebar.write("Macro-F1 test: " + ", ".join(f"{k}: {v:.3f}" for k, v in cfg["test_macro_f1"].items()))
st.sidebar.caption(f"Dibuat {cfg['created_utc']} · seed {cfg['seed']}")

st.title("🛵 Klasifikasi Jenis Keluhan Transportasi Online")
st.write("Masukkan keluhan pengguna Gojek/Grab/Maxim. Sistem menentukan kategorinya: "
         "**Driver, Aplikasi, Pembayaran, Order, Promo, Lainnya**.")

contoh = ["", "drivernya ngebut parah dan ga sopan", "saldo kepotong dua kali padahal order batal",
          "kode voucher dibilang tidak valid", "gk bs bayar pake qris dr kmrn"]
pilih = st.selectbox("Contoh input (opsional)", contoh)
teks = st.text_area("Teks keluhan", value=pilih, height=100, max_chars=600)

if st.button("Klasifikasi", type="primary"):
    st.session_state["hasil"] = clf.predict(teks)
    st.session_state["teks"] = teks

r = st.session_state.get("hasil")
if r and r.get("model_version") == version:
    if "prediksi" not in r:
        st.error(r["pesan"])
    else:
        col1, col2 = st.columns(2)
        col1.metric("Kategori", r["prediksi"])
        col2.metric("Confidence", f"{r['confidence']:.0%}")
        st.caption(r["deskripsi"])
        if r.get("pesan"):
            st.warning(r["pesan"])
        st.bar_chart(pd.DataFrame(r["top3"], columns=["kategori", "probabilitas"]).set_index("kategori"))
        st.write("Kata yang dikenali model:", ", ".join(r["kata_dikenali"]) or "-")
        st.caption(f"Hasil preprocessing: `{r['teks_preprocessed']}` · {r['response_ms']} ms · "
                   f"id {r['request_id']}")

        st.subheader("Umpan balik")
        labels = list(clf.pipe.classes_)
        benar = st.radio("Apakah kategori sudah benar?", ["Ya", "Tidak"], horizontal=True)
        koreksi = r["prediksi"]
        if benar == "Tidak":
            koreksi = st.selectbox("Kategori yang benar", [l for l in labels if l != r["prediksi"]])
        if st.button("Kirim umpan balik"):
            clf.feedback(r["request_id"], st.session_state["teks"], r["prediksi"], koreksi)
            st.success("Terima kasih! Umpan balik disimpan (anonim).")

with st.expander("Log anonim terbaru"):
    if LOG_FILE.exists():
        st.dataframe(pd.read_csv(LOG_FILE).tail(15))
    if FEEDBACK_FILE.exists():
        st.write("Umpan balik:")
        st.dataframe(pd.read_csv(FEEDBACK_FILE).tail(15))
