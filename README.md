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
- Tautan: https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-commentsmbg-program
- Berkas: `comment_sentiment.csv`
- Lisensi: [isi sesuai halaman dataset di Kaggle]
- Tanggal akses: 5 Desember 2026
- Catatan: setelah penghapusan duplikat tersisa 4.996 komentar, dibagi stratified 70/15/15
  (seed 42). Label dataset tampaknya dihasilkan model otomatis (ada kolom Confidence Score),
  dan seluruh komentar berasal dari satu video YouTube.

## Metodologi
- Preprocessing: [isi sesuai notebook: pembersihan baris kosong dan duplikat, normalisasi teks]
- Model dasar: `indobenchmark/indobert-lite-base-p1`
- Penanganan ketidakseimbangan kelas: class weights (`balanced`)
- Pelatihan: learning rate 2e-5, batch 32, max length 128, weight decay 0,01,
  epoch terbaik 4 (dipilih berdasarkan Macro F1 validasi)

## Hasil evaluasi (data uji, n = 750)
| Model | Accuracy | Macro F1 |
|---|---|---|
| IndoBERT-lite | 0,7773 | 0,6806 |
| TF-IDF + Logistic Regression (baseline) | 0,7653 | 0,6461 |

F1 per kelas (IndoBERT): Negatif 0,8485, Netral 0,4785, Positif 0,7147.

Confusion Matrix: ![Confusion Matrix](assets/confusion_matrix.png)

## Cara menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tautan terkait
- Hugging Face Hub: https://huggingface.co/perkedelkentang/mbg-indobert
- Postingan LinkedIn: [isi tautan postingan]
