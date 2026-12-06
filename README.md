# MBG Insight

Analisis sentimen komentar berbahasa Indonesia terhadap program Makan Bergizi Gratis (MBG)
menggunakan IndoBERT-lite. Proyek Akhir I, Cyber Academy Divisi Artificial Intelligence,
CPS Laboratory. Kelompok 3.

## Deskripsi
Komentar warganet tentang program MBG sangat banyak dan beragam sehingga sulit dibaca satu per satu.
Proyek ini membangun model yang mengklasifikasikan komentar ke tiga kelas sentimen
(Negatif, Netral, Positif) dan menyajikannya dalam aplikasi web.

## Demo
- Aplikasi Streamlit: https://mbg-insight-rtivrxmnk2pluma2bqglfj.streamlit.app
- Tangkapan layar: ![Demo](assets/demo.png)

## Dataset
- Nama: Indonesian YouTube Comments: MBG Program
- Penyusun: dzikriraihan (Kaggle)
- Tautan: https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-comments-mbg-program
- Berkas: `comment_sentiment.csv`
- Lisensi: [isi sesuai halaman dataset di Kaggle]
- Tanggal akses: 6 Desember 2026
- Jumlah data: 5.035 baris mentah, 4.996 setelah penghapusan duplikat (39 duplikat).
- Kelas: Negatif 3.446, Netral 420, Positif 1.130 (rasio kelas terbesar : terkecil sekitar 8,2).
- Pembagian stratified 70/15/15 dengan seed 42: latih 3.496, validasi 750, uji 750.
- Catatan: label dataset tampaknya dihasilkan model otomatis (ada kolom Confidence Score),
  dan seluruh komentar berasal dari satu video YouTube. Kolom identitas komentator tidak dipakai.

## Metodologi
- Preprocessing: normalisasi minimal di `mbg_core.py` (decode HTML, NFKC, hapus URL,
  mention diganti `@user`, emoji umum diganti nama deskriptifnya, huruf berulang dipangkas).
  Fungsi yang sama dipakai di notebook dan di aplikasi.
- Model dasar: `indobenchmark/indobert-lite-base-p1`, panjang maksimal 128 token
  (menampung 95,5% komentar tanpa terpotong).
- Penanganan ketidakseimbangan kelas: class weights (`balanced`). Konfigurasi terpilih
  berdasarkan Macro F1 data validasi (eksperimen E5).
- Pelatihan: learning rate 2e-5, batch 32, weight decay 0,01, warmup 0,1, epoch terbaik 4,
  seed 42. Data uji hanya dipakai sekali untuk evaluasi akhir.

## Hasil evaluasi (data uji, n = 750)
| Model | Accuracy | Macro F1 |
|---|---|---|
| IndoBERT-lite (E5) | 0,7800 | 0,6836 |
| TF-IDF + Logistic Regression (baseline) | 0,7653 | 0,6461 |
| Majority class | 0,6893 | 0,2720 |

F1 per kelas (IndoBERT): Negatif 0,8502, Netral 0,4785, Positif 0,7221.
Kesalahan yang paling sering: Negatif diprediksi Netral (51), Negatif diprediksi Positif (46),
dan Positif diprediksi Negatif (34).

Confusion Matrix: ![Confusion Matrix](assets/confusion_matrix.png)

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tautan terkait
- Hugging Face Hub: https://huggingface.co/Saikiii-skert/mbg-indobert
- Postingan LinkedIn: [isi tautan postingan]
