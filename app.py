"""MBG Insight: analisis sentimen komentar publik tentang program Makan Bergizi Gratis.

Aplikasi Streamlit dengan tiga halaman:
1. Analisis Komentar            -> prediksi satu komentar + kata yang berpengaruh
2. Analisis Massal & Dashboard  -> unggah CSV, prediksi banyak komentar, ringkasan, unduh hasil
3. Informasi Model              -> metrik, eksperimen, confusion matrix, keterbatasan

Model dimuat dari Hugging Face Hub. Preprocessing memakai mbg_core.py, berkas yang
sama dengan notebook pelatihan, sehingga tidak ada training-serving skew.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mbg_core as core

HF_REPO_ID = os.environ.get("MBG_HF_REPO", "Saikiii-skert/mbg-indobert")
ASSETS = Path(__file__).parent / "assets"
COLORS = {"Negatif": "#B3261E", "Netral": "#8A8F98", "Positif": "#1D6FA3"}
COLOR_SCALE = alt.Scale(domain=core.LABELS, range=[COLORS[l] for l in core.LABELS])

st.set_page_config(page_title="MBG Insight", page_icon="🍱", layout="wide")

st.markdown(
    """
    <style>
    .mbg-note {border-left: 4px solid #B3261E; background: #FDF0EF; padding: .7rem .9rem;
               border-radius: 0 6px 6px 0; font-size: .92rem; line-height: 1.5;}
    .mbg-badge {display: inline-block; padding: .25rem .8rem; border-radius: 999px;
                color: #fff; font-weight: 700; font-size: 1.1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- MODEL-START (bagian yang menyentuh torch, transformers, dan jaringan) ----------


@st.cache_resource(show_spinner="Memuat model dari Hugging Face Hub (pertama kali bisa 1-2 menit) ...")
def load_resources(repo_id: str) -> dict:
    import torch  # noqa: F401  (dipastikan terpasang sebelum model dimuat)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForSequenceClassification.from_pretrained(repo_id)
    model.eval()
    return {"tokenizer": tokenizer, "model": model}


@st.cache_data(show_spinner=False, ttl=3600)
def load_meta(repo_id: str) -> dict:
    """Membaca training_config.json dan eval_results.json dari repo model."""
    from huggingface_hub import hf_hub_download

    meta = {}
    for key, name in [("config", "training_config.json"), ("eval", "eval_results.json")]:
        try:
            with open(hf_hub_download(repo_id, name), encoding="utf-8") as f:
                meta[key] = json.load(f)
        except Exception:
            meta[key] = {}
    return meta


def make_proba_fn(res: dict, max_len: int):
    import torch

    tokenizer, model = res["tokenizer"], res["model"]

    def proba(texts):
        enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=True,
                        return_tensors="pt")
        with torch.no_grad():
            logits = model(**enc).logits
        return torch.softmax(logits.float(), dim=-1).numpy()

    return proba


# ---- MODEL-END ------------------------------------------------------------------------


def get_model():
    """Memuat model dan mengembalikan (fungsi proba, meta). Berhenti dengan pesan jelas bila gagal."""
    try:
        res = load_resources(HF_REPO_ID)
        meta = load_meta(HF_REPO_ID)
    except Exception as e:  # jaringan, repo salah, memori, dll.
        st.error(
            f"Model tidak dapat dimuat dari `{HF_REPO_ID}`. Periksa bahwa repo tersebut publik dan "
            f"`requirements.txt` sudah benar, lalu coba muat ulang halaman. (Detail: {type(e).__name__})"
        )
        st.stop()
    max_len = int(meta.get("config", {}).get("max_len", 128))
    return make_proba_fn(res, max_len), meta


def prob_chart(probs) -> alt.Chart:
    data = pd.DataFrame({"Sentimen": core.LABELS, "Peluang": [float(p) for p in probs]})
    return (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X("Peluang:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Sentimen:N", sort=core.LABELS, title=None),
            color=alt.Color("Sentimen:N", scale=COLOR_SCALE, legend=None),
            tooltip=["Sentimen", alt.Tooltip("Peluang:Q", format=".1%")],
        )
        .properties(height=150)
    )


def count_chart(summary: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(summary)
        .mark_bar()
        .encode(
            x=alt.X("Sentimen:N", sort=core.LABELS, title=None),
            y=alt.Y("Jumlah:Q"),
            color=alt.Color("Sentimen:N", scale=COLOR_SCALE, legend=None),
            tooltip=["Sentimen", "Jumlah", alt.Tooltip("Persentase:Q", format=".2f")],
        )
        .properties(height=300)
    )


def show_message(level: str, message: str) -> None:
    if not message:
        return
    {"error": st.error, "warning": st.warning, "info": st.info}.get(level, st.info)(message)


# =============================================================================
# Halaman 1: Analisis Komentar
# =============================================================================
EXAMPLES = {
    "Contoh positif": "Programnya bagus banget, anak-anak jadi semangat sekolah dan gizinya terpenuhi 👍",
    "Contoh negatif": "MBG ini pemborosan anggaran, pengawasannya lemah dan rawan dikorupsi.",
    "Contoh netral": "Hari ini dapur MBG di sekolah anak saya mulai beroperasi, menunya nasi dan ayam.",
}


def page_single() -> None:
    st.header("Analisis Komentar")
    st.write("Tulis atau tempel satu komentar tentang program Makan Bergizi Gratis. "
             "Model akan memprediksi sentimennya: **Negatif**, **Netral**, atau **Positif**.")
    proba, _ = get_model()

    st.session_state.setdefault("single_text", "")
    cols = st.columns(len(EXAMPLES))
    for col, (name, txt) in zip(cols, EXAMPLES.items()):
        if col.button(name, key=f"ex_{name}", width="stretch"):
            st.session_state["single_text"] = txt
            st.session_state.pop("single_result", None)

    text = st.text_area("Komentar", key="single_text", height=150,
                        placeholder="Contoh: Programnya bagus, tapi pengawasannya harus diperketat.")

    if st.button("Analisis sentimen", type="primary"):
        check = core.check_input(text)
        show_message(check.level, check.message)
        if not check.ok:
            st.session_state.pop("single_result", None)
        else:
            with st.spinner("Menganalisis ..."):
                probs = proba([check.text])[0]
                importance = core.word_importance(check.text, proba)
            st.session_state["single_result"] = {
                "check": check, "probs": probs, "importance": importance}

    result = st.session_state.get("single_result")
    if not result:
        return
    probs, check = result["probs"], result["check"]
    if check.level in ("warning", "info"):
        show_message(check.level, check.message)
    idx = int(np.argmax(probs))
    label = core.LABELS[idx]

    st.subheader("Hasil prediksi")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown(f'<span class="mbg-badge" style="background:{COLORS[label]}">{label}</span>',
                    unsafe_allow_html=True)
        st.metric("Keyakinan model", f"{probs[idx]:.1%}")
        if probs[idx] < 0.6:
            st.caption("Keyakinan di bawah 60%: model ragu antar kelas, tafsirkan dengan hati-hati.")
    with c2:
        st.altair_chart(prob_chart(probs), width="stretch")

    with st.expander("Teks setelah normalisasi (yang dilihat model)"):
        st.write(check.text)
    with st.expander("Kata yang paling berpengaruh"):
        imp = result["importance"]
        if imp.empty:
            st.write("Komentar terlalu pendek untuk analisis pengaruh kata.")
        else:
            st.caption("Setiap kata dihapus satu per satu, lalu diukur seberapa turun peluang kelas "
                       "yang diprediksi. Nilai positif berarti kata itu mendukung prediksi. Ini "
                       "menggambarkan perilaku model, bukan hubungan sebab-akibat dalam bahasa.")
            st.dataframe(imp.rename(columns={"kata": "Kata", "pengaruh": "Pengaruh"}),
                         width="stretch", hide_index=True)


# =============================================================================
# Halaman 2: Analisis Massal & Dashboard
# =============================================================================
def page_batch() -> None:
    st.header("Analisis Massal & Dashboard")
    st.write("Unggah berkas CSV berisi banyak komentar, pilih kolom teksnya, lalu model akan "
             f"memprediksi semuanya (maksimal {core.MAX_ROWS_BATCH:,} baris pertama).")
    proba, _ = get_model()

    up = st.file_uploader("Unggah CSV", type=["csv"])
    if up is None:
        st.info("Belum ada berkas. Contoh yang cocok: `comment_sentiment.csv` dari dataset Kaggle "
                "atau CSV apa pun yang punya kolom komentar.")
        return
    try:
        df = core.read_uploaded_csv(up.getvalue())
    except core.CsvError as e:
        st.error(str(e))
        return

    st.caption(f"Berkas terbaca: {len(df):,} baris, {df.shape[1]} kolom.")
    default = core.guess_text_column(df)
    cols = list(df.columns)
    column = st.selectbox("Kolom yang berisi komentar", cols,
                          index=cols.index(default) if default in cols else 0)
    try:
        prepared, info = core.prepare_batch(df, column)
    except core.CsvError as e:
        st.error(str(e))
        return
    if info["rows_truncated"]:
        st.warning(f"CSV berisi {info['rows_total']:,} baris. Hanya {info['rows_used']:,} baris "
                   "pertama yang dianalisis.")
    if info["rows_invalid"]:
        st.warning(f"{info['rows_invalid']:,} baris dilewati karena kosong atau tidak berisi teks.")
    with st.expander("Pratinjau data (5 baris pertama)"):
        preview = df.drop(columns=[c for c in core.PII_COLS if c in df.columns]).head(5)
        st.dataframe(preview, width="stretch", hide_index=True)

    signature = (up.name, up.size, column)
    if st.button("Jalankan analisis", type="primary"):
        valid = prepared[prepared["_valid"]]
        bar = st.progress(0.0, text="Memprediksi ...")
        probs = core.predict_in_batches(valid["_text"].tolist(), proba, batch_size=32,
                                        progress=lambda f: bar.progress(f, text="Memprediksi ..."))
        bar.empty()
        pred = probs.argmax(1)
        out = pd.DataFrame({
            "Komentar": valid[column].astype(str).values,
            "Sentimen": [core.LABELS[i] for i in pred],
            "Kepercayaan": probs.max(1).round(4),
            **{f"P_{l}": probs[:, i].round(4) for i, l in enumerate(core.LABELS)},
        })
        st.session_state["batch_result"] = {"sig": signature, "df": out,
                                            "texts": valid["_text"].tolist()}

    res = st.session_state.get("batch_result")
    if not res or res["sig"] != signature:
        return
    out, texts = res["df"], res["texts"]

    st.subheader("Ringkasan")
    summary = core.sentiment_summary(out["Sentimen"])
    m = st.columns(4)
    m[0].metric("Komentar dianalisis", f"{len(out):,}")
    for col, l in zip(m[1:], core.LABELS):
        row = summary[summary["Sentimen"] == l].iloc[0]
        col.metric(l, f"{int(row['Jumlah']):,}", f"{row['Persentase']:.1f}%", delta_color="off")
    left, right = st.columns([3, 2])
    with left:
        st.altair_chart(count_chart(summary), width="stretch")
    with right:
        st.dataframe(summary, width="stretch", hide_index=True)

    st.subheader("Kata yang sering muncul per sentimen")
    tcols = st.columns(3)
    labels_arr = out["Sentimen"].values
    for col, l in zip(tcols, core.LABELS):
        terms = core.top_terms([t for t, y in zip(texts, labels_arr) if y == l], k=10)
        col.markdown(f"**{l}**")
        if terms:
            col.dataframe(pd.DataFrame(terms, columns=["Kata", "Jumlah"]),
                          width="stretch", hide_index=True)
        else:
            col.caption("Tidak ada data.")
    st.caption("Kata umum (stopword) disaring, kecuali kata negasi seperti tidak, bukan, belum, jangan.")

    st.subheader("Tabel hasil")
    pick = st.multiselect("Tampilkan sentimen", core.LABELS, default=core.LABELS)
    shown = out[out["Sentimen"].isin(pick)]
    st.dataframe(shown, width="stretch", hide_index=True)
    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="hasil_sentimen_mbg.csv", mime="text/csv")
    st.caption("Berkas hasil hanya memuat teks komentar dan prediksi. Kolom identitas komentator "
               "tidak disertakan.")


# =============================================================================
# Halaman 3: Informasi Model
# =============================================================================
def page_model() -> None:
    st.header("Informasi Model")
    meta = load_meta_safe()
    cfg, ev = meta.get("config", {}), meta.get("eval", {})

    st.markdown(
        f"Model **IndoBERT-lite** (`indobenchmark/indobert-lite-base-p1`, arsitektur ALBERT, sekitar "
        f"11,7 juta parameter) yang di-*fine-tune* untuk klasifikasi sentimen tiga kelas. "
        f"Bobot tersimpan di [Hugging Face Hub](https://huggingface.co/{HF_REPO_ID})."
    )

    if not ev:
        st.info("Berkas `eval_results.json` belum dapat dibaca dari Hugging Face Hub, "
                "sehingga metrik tidak ditampilkan.")
    else:
        test = ev.get("test", {})
        st.subheader(f"Hasil pada data uji (n = {test.get('n_test', '-')})")
        rows = []
        for key, name in [("majority", "Majority class"),
                          ("baseline", (test.get("baseline") or {}).get("name", "Baseline TF-IDF + LR")),
                          ("indobert", "IndoBERT-lite (model akhir)")]:
            r = test.get(key)
            if r:
                rows.append({"Model": name, "Accuracy": r["accuracy"], "Macro F1": r["macro_f1"],
                             **{f"F1 {l}": r["per_class_f1"].get(l) for l in core.LABELS}})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        st.caption("Macro F1 adalah metrik utama karena kelas tidak seimbang (Negatif sekitar 69%, "
                   "Netral sekitar 8%). Model yang selalu menebak Negatif sudah mencapai accuracy "
                   "sekitar 69% tetapi Macro F1 hanya sekitar 0,27.")

        cm = test.get("confusion_matrix")
        labels = test.get("labels", core.LABELS)
        if cm:
            st.subheader("Confusion matrix (data uji)")
            long = pd.DataFrame([{"Asli": labels[i], "Prediksi": labels[j], "Jumlah": cm[i][j]}
                                 for i in range(len(labels)) for j in range(len(labels))])
            base = alt.Chart(long).encode(
                x=alt.X("Prediksi:N", sort=labels), y=alt.Y("Asli:N", sort=labels))
            heat = base.mark_rect().encode(color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="reds"),
                                                           legend=None))
            txt = base.mark_text(fontSize=16).encode(
                text="Jumlah:Q",
                color=alt.condition(alt.datum.Jumlah > 200, alt.value("white"), alt.value("black")))
            st.altair_chart((heat + txt).properties(height=300), width="stretch")

        exps = ev.get("validation_experiments")
        if exps:
            st.subheader("Eksperimen pada data validasi")
            st.caption("E0-E3 membandingkan strategi penanganan kelas tidak seimbang. E4 mengubah "
                       "learning rate, E5 membuang baris latih dengan Confidence Score < 0,6. "
                       "Pemilihan model hanya berdasarkan Macro F1 validasi.")
            st.dataframe(pd.DataFrame(exps), width="stretch", hide_index=True)

    if cfg:
        st.subheader("Konfigurasi pelatihan")
        keys = ["selected_experiment", "model_name", "max_len", "lr", "epochs", "batch_size",
                "weight_decay", "warmup_ratio", "imbalance", "oversample", "min_confidence",
                "best_epoch", "seed"]
        table = pd.DataFrame({"Parameter": [k for k in keys if k in cfg],
                              "Nilai": [str(cfg[k]) for k in keys if k in cfg]})
        st.dataframe(table, width="stretch", hide_index=True)
        if "split" in cfg:
            s = cfg["split"]
            st.caption(f"Pembagian data: train {s.get('train'):,} / validation {s.get('val'):,} / "
                       f"test {s.get('test'):,} (stratified, seed {s.get('seed')}).")

    images = [("training_history.png", "Kurva pelatihan"),
              ("sentiment_distribution.png", "Distribusi sentimen"),
              ("confusion_matrix_comparison.png", "Perbandingan confusion matrix dengan baseline")]
    shown = [(ASSETS / f, c) for f, c in images if (ASSETS / f).exists()]
    if shown:
        st.subheader("Gambar dari notebook")
        for path, caption in shown:
            st.image(str(path), caption=caption)

    st.subheader("Keterbatasan")
    st.markdown(
        "- Label dataset dihasilkan model otomatis (ada kolom *Confidence Score*), bukan anotasi manusia. "
        "Skor mengukur kesesuaian dengan label tersebut.\n"
        "- Seluruh komentar berasal dari **satu video YouTube**, sehingga hasil tidak mewakili opini "
        "seluruh masyarakat Indonesia.\n"
        "- Kelas Netral hanya 63 sampel di data uji, jadi F1 Netral berfluktuasi besar.\n"
        "- Komentar sangat pendek (3 kata atau kurang) paling sering salah.\n"
        "- Sarkasme, bahasa gaul baru, dan sentimen campuran masih sulit dikenali."
    )


def load_meta_safe() -> dict:
    try:
        return load_meta(HF_REPO_ID)
    except Exception:
        return {}


# =============================================================================
# Navigasi
# =============================================================================
PAGES = {
    "Analisis Komentar": page_single,
    "Analisis Massal & Dashboard": page_batch,
    "Informasi Model": page_model,
}

with st.sidebar:
    st.markdown("### 🍱 MBG Insight")
    choice = st.radio("Navigasi", list(PAGES), label_visibility="visible")
    st.divider()
    st.markdown(
        '<div class="mbg-note">Hasil prediksi <b>tidak mewakili keseluruhan opini publik</b>. '
        "Model dilatih dari komentar satu video YouTube dengan label otomatis.</div>",
        unsafe_allow_html=True,
    )
    st.caption("Proyek Akhir I · Cyber Academy Divisi AI · CPS Laboratory")

st.title("MBG Insight")
st.caption("Analisis sentimen komentar publik tentang program Makan Bergizi Gratis berbasis IndoBERT")
PAGES[choice]()
