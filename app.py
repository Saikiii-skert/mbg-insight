import re
import streamlit as st
from transformers import pipeline

MODEL_REPO = "perkedelkentang/mbg-indobert"

st.set_page_config(page_title="MBG Insight", page_icon="🍱")

st.title("MBG Insight")
st.write("Analisis sentimen komentar berbahasa Indonesia terhadap Program Makan Bergizi Gratis (MBG).")


def normalize_text(t):
    # Versi sederhana. Idealnya samakan dengan mbg_core.normalize_text
    # dari repositori GitHub proyek (yang dipakai saat training).
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


@st.cache_resource
def load_model():
    return pipeline("text-classification", model=MODEL_REPO, top_k=None)


try:
    clf = load_model()
except Exception as e:
    st.error("Model gagal dimuat. Periksa nilai MODEL_REPO di app.py.")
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
    bersih = normalize_text(teks)
    if len(bersih) < 3:
        st.warning("Masukkan komentar terlebih dahulu.")
    else:
        hasil = clf(bersih, truncation=True, max_length=128)[0]
        hasil = sorted(hasil, key=lambda x: x["score"], reverse=True)

        st.subheader("Hasil")
        st.write(f"Sentimen: **{hasil[0]['label']}**")
        st.write(f"Tingkat keyakinan: {hasil[0]['score'] * 100:.2f}%")

        st.write("Skor tiap kelas:")
        for h in hasil:
            st.write(f"{h['label']}: {h['score'] * 100:.2f}%")
            st.progress(float(h["score"]))

st.divider()
st.caption("Cyber Academy Divisi AI - CPS Laboratory | Kelompok 3")
