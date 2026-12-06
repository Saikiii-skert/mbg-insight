import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import mbg_core as core

MODEL_REPO = "Saikiii-skert/mbg-indobert"
MAX_LEN = 128
core.MAX_ROWS_BATCH = 1000  # batasi analisis massal agar tetap cepat di CPU

COLORS = {"Negatif": "#B3261E", "Netral": "#7A8793", "Positif": "#1F77B4"}

CONTOH = {
    "Positif": "Program ini sangat membantu anak-anak sekolah mendapat makanan bergizi.",
    "Negatif": "Menunya tidak layak dan banyak siswa keracunan, tolong dievaluasi.",
    "Netral": "Hari ini sekolah saya mulai menerima program MBG.",
}

st.set_page_config(page_title="MBG Insight", page_icon="🍱", layout="wide")


@st.cache_resource
def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
    model.eval()
    return tok, model


try:
    tokenizer, model = load_model()
except Exception as e:
    st.title("MBG Insight")
    st.error("Model belum dapat dimuat dari Hugging Face Hub. Silakan muat ulang halaman beberapa saat lagi.")
    st.caption(str(e))
    st.stop()


def proba_fn(texts):
    enc = tokenizer(list(texts), truncation=True, max_length=MAX_LEN,
                    padding=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    return torch.softmax(logits, dim=-1).cpu().numpy()


def badge(label):
    st.markdown(
        f"<span style='background:{COLORS[label]};color:white;padding:6px 18px;"
        f"border-radius:20px;font-weight:700;font-size:1.2rem'>{label}</span>",
        unsafe_allow_html=True,
    )


def prob_chart(probs):
    fig = go.Figure(go.Bar(
        x=[p * 100 for p in probs], y=core.LABELS, orientation="h",
        marker_color=[COLORS[l] for l in core.LABELS],
        text=[f"{p * 100:.1f}%" for p in probs], textposition="outside",
    ))
    fig.update_layout(height=230, margin=dict(l=0, r=30, t=10, b=0),
                      xaxis=dict(range=[0, 105], title="%"),
                      yaxis=dict(autorange="reversed"))
    return fig


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    halaman = st.radio("Navigasi", ["Analisis Komentar", "Analisis Massal & Dashboard", "Informasi Model"])
    st.divider()
    st.info("Hasil prediksi **tidak mewakili keseluruhan opini publik**. "
            "Model dilatih dari komentar satu video YouTube dengan label otomatis.")
    st.caption("Proyek Akhir I · Cyber Academy Divisi AI · CPS Laboratory · Kelompok 3")

st.title("MBG Insight")
st.write("Analisis sentimen komentar berbahasa Indonesia terhadap Program Makan Bergizi Gratis (MBG).")

# ------------------------------------------------------ halaman 1: komentar
if halaman == "Analisis Komentar":
    pilihan = st.selectbox("Contoh komentar (opsional)", ["-"] + list(CONTOH))
    teks = st.text_area("Masukkan komentar:",
                        value="" if pilihan == "-" else CONTOH[pilihan], height=120)

    if st.button("Analisis Sentimen", type="primary"):
        cek = core.check_input(teks)
        if not cek.ok:
            st.warning(cek.message)
        else:
            if cek.level == "warning":
                st.info(cek.message)
            try:
                n_token = len(tokenizer(cek.text, truncation=False)["input_ids"])
                if n_token > MAX_LEN:
                    st.info(f"Komentar mencapai {n_token} token. Hanya {MAX_LEN} token pertama yang dianalisis.")

                probs = proba_fn([cek.text])[0]
                idx = int(np.argmax(probs))
                label = core.LABELS[idx]

                kiri, kanan = st.columns([1, 2])
                with kiri:
                    st.subheader("Hasil prediksi")
                    badge(label)
                    st.metric("Tingkat keyakinan", f"{probs[idx] * 100:.1f}%")
                with kanan:
                    st.subheader("Peluang setiap kelas")
                    st.plotly_chart(prob_chart(probs), width="stretch")

                with st.spinner("Menghitung kata yang berpengaruh..."):
                    imp = core.word_importance(cek.text, proba_fn)
                st.subheader("Kata paling berpengaruh (occlusion)")
                if imp.empty:
                    st.caption("Komentar terlalu pendek untuk analisis kata.")
                else:
                    imp = imp.sort_values("pengaruh")
                    fig = go.Figure(go.Bar(
                        x=imp["pengaruh"], y=imp["kata"], orientation="h",
                        marker_color=[COLORS[label] if v >= 0 else "#9AA5B1" for v in imp["pengaruh"]],
                    ))
                    fig.update_layout(height=320, margin=dict(l=0, r=10, t=10, b=0),
                                      xaxis_title=f"pengaruh terhadap peluang {label}")
                    st.plotly_chart(fig, width="stretch")
                    st.caption("Diukur dengan menghapus kata satu per satu lalu melihat perubahan peluang. "
                               "Ini menggambarkan perilaku model, bukan bukti sebab-akibat.")
            except Exception:
                st.warning("Komentar ini belum dapat dianalisis. Coba ubah atau persingkat teksnya.")

# ------------------------------------------------------- halaman 2: massal
elif halaman == "Analisis Massal & Dashboard":
    st.subheader("Analisis Massal")
    st.write("Unggah berkas CSV berisi komentar. Model akan mengklasifikasikan setiap baris, "
             f"maksimal {core.MAX_ROWS_BATCH:,} baris pertama.")
    berkas = st.file_uploader("Berkas CSV", type=["csv"])

    if berkas is None:
        st.info("Belum ada berkas yang diunggah.")
    else:
        try:
            raw = core.read_uploaded_csv(berkas.getvalue())
            tebakan = core.guess_text_column(raw)
            kolom = st.selectbox("Kolom teks komentar", list(raw.columns),
                                 index=list(raw.columns).index(tebakan) if tebakan in raw.columns else 0)
            st.caption(f"Pratinjau: {len(raw):,} baris, {raw.shape[1]} kolom.")
            st.dataframe(raw.head(5), width="stretch")

            if st.button("Jalankan Analisis Massal", type="primary"):
                data, info = core.prepare_batch(raw, kolom)
                valid = data[data["_valid"]].copy()
                bar = st.progress(0.0, text="Menganalisis komentar...")
                probs = core.predict_in_batches(valid["_text"].tolist(), proba_fn,
                                                progress=lambda p: bar.progress(p, text="Menganalisis komentar..."))
                bar.empty()
                valid["Sentimen"] = [core.LABELS[i] for i in probs.argmax(axis=1)]
                valid["Keyakinan"] = probs.max(axis=1).round(4)
                st.session_state["massal"] = (valid, info, kolom)
        except core.CsvError as e:
            st.warning(str(e))
        except Exception:
            st.warning("Berkas belum dapat diproses. Pastikan formatnya CSV dengan kolom teks komentar.")

    if "massal" in st.session_state:
        valid, info, kolom = st.session_state["massal"]
        if info["rows_truncated"]:
            st.info(f"CSV memiliki {info['rows_total']:,} baris. Hanya {info['rows_used']:,} baris pertama yang dianalisis.")
        if info["rows_invalid"]:
            st.info(f"{info['rows_invalid']} baris dilewati karena kosong atau tidak berisi teks.")

        ringkas = core.sentiment_summary(valid["Sentimen"])
        st.subheader("Dashboard")
        kolom_metrik = st.columns(3)
        for c, (_, r) in zip(kolom_metrik, ringkas.iterrows()):
            c.metric(r["Sentimen"], f"{int(r['Jumlah']):,}", f"{r['Persentase']:.1f}%", delta_color="off")

        fig = go.Figure(go.Bar(x=ringkas["Sentimen"], y=ringkas["Jumlah"],
                               marker_color=[COLORS[s] for s in ringkas["Sentimen"]],
                               text=ringkas["Persentase"].map(lambda v: f"{v:.1f}%"),
                               textposition="outside"))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="jumlah komentar")
        st.plotly_chart(fig, width="stretch")

        st.subheader("Kata yang sering muncul per sentimen")
        kol = st.columns(3)
        for c, lab in zip(kol, core.LABELS):
            with c:
                st.markdown(f"**{lab}**")
                terms = core.top_terms(valid.loc[valid["Sentimen"] == lab, "_text"], k=8)
                if terms:
                    st.dataframe(pd.DataFrame(terms, columns=["Kata", "Jumlah"]),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("Tidak ada data.")

        st.subheader("Hasil per komentar")
        hasil = valid[[kolom, "Sentimen", "Keyakinan"]]
        st.dataframe(hasil, width="stretch", height=300)
        st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_sentimen_mbg.csv", mime="text/csv")

# ------------------------------------------------------- halaman 3: model
else:
    st.subheader("Informasi Model")
    st.markdown(
        """
**Sumber data**
Indonesian YouTube Comments: MBG Program (dzikriraihan, Kaggle), berkas `comment_sentiment.csv`.
4.996 komentar setelah penghapusan duplikat, dibagi stratified 70/15/15 (seed 42).

**Model**
IndoBERT-lite (`indobenchmark/indobert-lite-base-p1`) yang di-fine-tune untuk tiga kelas
(Negatif, Netral, Positif) dengan class weights. Bobot disimpan di
[Hugging Face Hub](https://huggingface.co/Saikiii-skert/mbg-indobert).
"""
    )
    st.markdown("**Kinerja pada data uji (n = 750)**")
    tabel = pd.DataFrame({
        "Model": ["IndoBERT-lite", "TF-IDF + Logistic Regression", "Majority class"],
        "Accuracy": [0.7800, 0.7653, 0.6893],
        "Macro F1": [0.6836, 0.6461, 0.2720],
    })
    st.dataframe(tabel, hide_index=True, width="stretch")

    f1 = {"Negatif": 0.8502, "Netral": 0.4785, "Positif": 0.7221}
    fig = go.Figure(go.Bar(x=list(f1), y=list(f1.values()), marker_color=[COLORS[k] for k in f1],
                           text=[f"{v:.3f}" for v in f1.values()], textposition="outside"))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(range=[0, 1]),
                      yaxis_title="F1 per kelas (IndoBERT)")
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Keterbatasan**")
    st.markdown(
        """
- Sulit mengenali sarkasme, bahasa gaul baru, dan komentar bersentimen campuran.
- Label dataset tampaknya dihasilkan model otomatis, sehingga metrik mengukur kesesuaian
  dengan label tersebut, bukan dengan anotasi manusia.
- Seluruh data berasal dari satu video YouTube, jadi tidak mewakili keseluruhan opini publik.
- Kelas Netral paling sulit dikenali (hanya 63 komentar di data uji).
"""
    )
