import streamlit as st
from transformers import pipeline

import mbg_core as core

MODEL_REPO = "Saikiii-skert/mbg-indobert"
MAX_LEN = 128

st.set_page_config(page_title="MBG Insight", page_icon="🍱")

st.title("MBG Insight")
st.write("Analisis sentimen komentar berbahasa Indonesia terhadap Program Makan Bergizi Gratis (MBG).")


@st.cache_resource
def load_model():
    return pipeline("text-classification", model=MODEL_REPO, top_k=None)


try:
    clf = load_model()
except Exception as e:
    st.error("Model belum dapat dimuat dari Hugging Face Hub. Silakan muat ulang halaman beberapa saat lagi.")
    st.caption(str(e))
    st.stop()

contoh = [
    "Program ini sangat membantu anak-anak sekolah mendapat makanan bergizi.",
    "Menunya tidak layak dan banyak siswa keracunan, tolong dievaluasi.",
    "Hari ini sekolah saya mulai menerima program MBG.",
]

pilihan = st.selectbox("Contoh komentar (opsional)", ["-"] + contoh)
teks = st.text_area(
    "Masukkan komentar:",
    value="" if pilihan == "-" else pilihan,
    height=120,
)

if st.button("Analisis Sentimen"):
    cek = core.check_input(teks)

    if not cek.ok:
        st.warning(cek.message)
    else:
        if cek.level == "warning":
            st.info(cek.message)

        try:
            n_token = len(clf.tokenizer(cek.text, truncation=False)["input_ids"])
            if n_token > MAX_LEN:
                st.info(f"Komentar mencapai {n_token} token. Hanya {MAX_LEN} token pertama yang dianalisis.")

            hasil = clf(cek.text, truncation=True, max_length=MAX_LEN)[0]
            hasil = sorted(hasil, key=lambda x: x["score"], reverse=True)

            st.subheader("Hasil")
            st.write(f"Sentimen: **{hasil[0]['label']}**")
            st.write(f"Tingkat keyakinan: {hasil[0]['score'] * 100:.2f}%")

            st.write("Peluang tiap kelas:")
            for h in hasil:
                st.write(f"{h['label']}: {h['score'] * 100:.2f}%")
                st.progress(float(h["score"]))
        except Exception:
            st.warning("Komentar ini belum dapat dianalisis. Coba ubah atau persingkat teksnya.")

st.divider()

with st.expander("Tentang model dan keterbatasan", expanded=True):
    st.markdown(
        """
**Sumber data**
Indonesian YouTube Comments: MBG Program (dzikriraihan, Kaggle), berkas `comment_sentiment.csv`.
Seluruh komentar berasal dari satu video YouTube.

**Model**
IndoBERT-lite (`indobenchmark/indobert-lite-base-p1`) yang di-fine-tune untuk tiga kelas:
Negatif, Netral, dan Positif. Bobot model disimpan di Hugging Face Hub (`Saikiii-skert/mbg-indobert`).

**Kinerja pada data uji (n = 750)**
Accuracy 0,7800 dan Macro F1 0,6836. F1 per kelas: Negatif 0,8502, Netral 0,4785, Positif 0,7221.
Kelas Netral adalah kelas yang paling sulit dikenali.

**Keterbatasan**
- Sulit mengenali sarkasme, bahasa gaul baru, dan komentar bersentimen campuran.
- Label pada dataset tampaknya dihasilkan model otomatis, sehingga metrik mengukur kesesuaian
  dengan label tersebut, bukan dengan anotasi manusia.
- Hasil prediksi **tidak mewakili keseluruhan opini publik**.
"""
    )

st.caption("Cyber Academy Divisi AI - CPS Laboratory | Kelompok 3")
