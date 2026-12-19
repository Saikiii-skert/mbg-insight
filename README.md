# MBG Insight

**Analisis Sentimen Opini Publik terhadap Program Makan Bergizi Gratis Berbasis IndoBERT**

Proyek Akhir I · Cyber Academy Divisi Artificial Intelligence · CPS Laboratory · Kelompok 3

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://mbg-insight-9d47xcykt2feeuakkadwdx.streamlit.app)
[![Hugging Face](https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/Saikiii-skert/mbg-indobert)
[![Dataset](https://img.shields.io/badge/Dataset-Kaggle-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-comments-mbg-program)

## Tautan Proyek

| Item | Tautan |
|---|---|
| Aplikasi Streamlit | https://mbg-insight-9d47xcykt2feeuakkadwdx.streamlit.app |
| Model di Hugging Face Hub | https://huggingface.co/Saikiii-skert/mbg-indobert |
| Notebook pelatihan | [`Ferdyon_Choirul_M_101012500093.ipynb`](Ferdyon_Choirul_M_101012500093.ipynb) |
| Dataset (Kaggle) | https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-comments-mbg-program |
| Postingan LinkedIn | *(isi setelah dipublikasikan)* |

## Daftar Isi

1. [Ringkasan](#ringkasan)
2. [Fitur Aplikasi](#fitur-aplikasi)
3. [Hasil Utama](#hasil-utama)
4. [Dataset](#dataset)
5. [Metodologi](#metodologi)
6. [Eksperimen dan Validasi](#eksperimen-dan-validasi)
7. [Analisis Kesalahan](#analisis-kesalahan)
8. [Keterbatasan dan Etika](#keterbatasan-dan-etika)
9. [Struktur Repositori](#struktur-repositori)
10. [Cara Menjalankan](#cara-menjalankan)
11. [Memakai Model dari Hugging Face](#memakai-model-dari-hugging-face)
12. [Reproduksibilitas](#reproduksibilitas)
13. [Pengembangan Lanjutan](#pengembangan-lanjutan)
14. [Tim](#tim)
15. [Referensi](#referensi)

## Ringkasan

Program Makan Bergizi Gratis (MBG) memicu ribuan komentar di media sosial dengan opini yang sangat beragam. Membaca semuanya secara manual lambat dan rentan bias. Proyek ini membangun pipeline *end-to-end* yang mengklasifikasikan sentimen komentar YouTube berbahasa Indonesia ke tiga kelas: **Negatif**, **Netral**, dan **Positif**.

Pertanyaan yang dijawab proyek ini:

1. Seberapa baik IndoBERT-lite (`indobenchmark/indobert-lite-base-p1`) yang di-*fine-tune* mengklasifikasikan sentimen komentar MBG, diukur dengan **Macro F1** pada data uji, dibandingkan baseline TF-IDF + Logistic Regression?
2. Strategi penanganan ketidakseimbangan kelas mana yang paling membantu kelas minoritas (Netral), dan kesalahan apa yang masih tersisa?

Prinsip yang dijaga sepanjang proyek:

- Data uji tidak dipakai untuk memilih model atau hyperparameter apa pun. Seluruh keputusan diambil dari data validasi, lalu data uji dievaluasi **satu kali**.
- Semua angka berasal dari eksekusi sel notebook, tidak ada yang ditulis manual.
- Seed tetap (`SEED = 42`), konfigurasi setiap eksperimen disimpan, dan hash dataset dicatat.
- Preprocessing saat pelatihan dan saat aplikasi berjalan memakai berkas yang sama (`mbg_core.py`), sehingga tidak ada *training-serving skew*.

## Fitur Aplikasi

Aplikasi Streamlit memiliki tiga halaman:

| Halaman | Fungsi |
|---|---|
| **Analisis Komentar** | Memprediksi sentimen satu komentar, menampilkan peluang tiap kelas, teks setelah normalisasi, dan kata yang paling berpengaruh (metode *occlusion*). Ada tiga contoh komentar siap pakai. |
| **Analisis Massal & Dashboard** | Unggah CSV, pilih kolom komentar (ditebak otomatis), jalankan prediksi massal dengan *progress bar*, lihat ringkasan jumlah dan persentase, grafik, kata yang sering muncul per sentimen, tabel hasil yang bisa difilter, dan unduh hasil sebagai CSV. |
| **Informasi Model** | Metrik data uji, perbandingan dengan baseline, confusion matrix, tabel eksperimen validasi, konfigurasi pelatihan, dan keterbatasan model. Data dibaca dari `eval_results.json` dan `training_config.json` di Hugging Face Hub. |

Penanganan input yang dilakukan aplikasi:

- Komentar kosong, hanya spasi, atau hanya simbol ditolak dengan pesan yang jelas.
- Komentar sangat pendek (kurang dari 3 kata) tetap diprediksi, tetapi diberi peringatan bahwa hasilnya kurang dapat diandalkan.
- Komentar sangat panjang tetap diprediksi, tetapi hanya sampai batas token model.
- CSV kosong, rusak, berformat biner, tanpa kolom, atau tanpa baris data ditolak dengan pesan yang ramah. Pemisah (`,` `;` tab `|`) dan encoding dideteksi otomatis.
- Prediksi massal dibatasi 5.000 baris pertama dan diproses per 32 komentar agar memori tetap kecil.
- Kolom identitas komentator (`Commenter Name`, `Commenter ID`, `Comment Link`, `Comment ID`) tidak ditampilkan dan tidak ikut dalam berkas hasil.

## Hasil Utama

Evaluasi pada **data uji** (750 komentar), dilakukan satu kali setelah semua keputusan model selesai.

| Model | Accuracy | Macro F1 | F1 Negatif | F1 Netral | F1 Positif |
|---|---|---|---|---|---|
| Majority class | 0,6893 | 0,2720 | 0,8161 | 0,0000 | 0,0000 |
| TF-IDF + Logistic Regression (balanced) | 0,7653 | 0,6461 | 0,8452 | 0,4306 | 0,6626 |
| **IndoBERT-lite (E5)** | **0,7867** | **0,6901** | **0,8554** | **0,4815** | **0,7335** |

IndoBERT-lite unggul **+0,0440 Macro F1** dibanding baseline terbaik. Laporan klasifikasi lengkap model akhir:

| Kelas | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negatif | 0,8962 | 0,8182 | 0,8554 | 517 |
| Netral | 0,3939 | 0,6190 | 0,4815 | 63 |
| Positif | 0,7151 | 0,7529 | 0,7335 | 170 |
| Macro avg | 0,6684 | 0,7301 | 0,6901 | 750 |

Confusion matrix data uji (baris = label dataset, kolom = prediksi):

| Asli \ Prediksi | Negatif | Netral | Positif |
|---|---|---|---|
| Negatif | 423 | 50 | 44 |
| Netral | 17 | 39 | 7 |
| Positif | 32 | 10 | 128 |

Catatan penting membaca hasil:

- **Accuracy menyesatkan** pada data ini. Model yang selalu menebak Negatif sudah mencapai accuracy 0,6893 tetapi Macro F1 hanya 0,2720. Karena itu Macro F1 dijadikan metrik utama.
- Macro F1 turun dari 0,7619 di validasi (E5) menjadi 0,6901 di uji. Selisih ini wajar karena E5 dipilih sebagai yang terbaik dari enam eksperimen pada data validasi, dan kelas Netral hanya memiliki 63 sampel di data validasi dan data uji, sehingga F1 Netral berfluktuasi besar.
- Skor mengukur **kesesuaian dengan label dataset** (*silver label*), bukan akurasi terhadap penilaian manusia. Lihat bagian [Dataset](#dataset).

## Dataset

| Atribut | Nilai |
|---|---|
| Nama | Indonesian YouTube Comments: MBG Program |
| Penyusun | dzikriraihan (Kaggle) |
| Berkas | `comment_sentiment.csv` |
| Ukuran mentah | 5.035 baris × 9 kolom, tanpa missing value |
| Tanggal akses | 2026-12-13 |
| SHA-256 | `a0283b93e120dd5c411bd37117c38879da21cdb39c6c7ec4c9fafd11d7956fba` |
| Lisensi | **Belum terverifikasi.** Halaman Kaggle yang dapat diakses tidak menampilkan lisensi. Karena itu berkas dataset tidak disertakan di repositori ini. Unduh sendiri dari tautan Kaggle di atas. |

Kolom yang dipakai: `Cleaned Comment` (teks) dan `Sentiment` (label). Kolom lain (`Comment ID`, `Comment Link`, `Commenter Name`, `Commenter ID`, `Comment`, `Likes`, `Confidence Score`) tidak dipakai sebagai fitur. `Confidence Score` hanya dipakai pada eksperimen E5 dan analisis kesalahan.

Distribusi kelas setelah pembersihan (4.996 komentar):

| Kelas | Jumlah | Persentase |
|---|---|---|
| Negatif | 3.446 | 68,98% |
| Positif | 1.130 | 22,62% |
| Netral | 420 | 8,41% |

Rasio kelas terbesar terhadap terkecil adalah **8,2 : 1**.

Temuan inspeksi data:

- **Label berasal dari model otomatis.** Adanya kolom `Confidence Score` mengindikasikan hal ini, dan halaman Kaggle tidak menjelaskan proses pelabelannya. Rata-rata confidence per kelas: Negatif 0,922, Netral 0,778, Positif 0,837. Sebanyak 452 baris memiliki confidence di bawah 0,6. Model yang dilatih di sini belajar meniru pelabel tersebut, termasuk kesalahannya.
- **Seluruh komentar berasal dari satu video** dengan 4.431 komentator unik. Sampel ini merepresentasikan audiens satu kanal, bukan masyarakat Indonesia secara umum.
- Terdapat 39 teks duplikat (termasuk 1 `Comment ID` ganda) dan 342 baris yang masih mengandung entitas HTML seperti `&quot;`.
- Panjang komentar sangat condong ke kanan: median 18 kata, persentil ke-95 sebesar 90 kata, maksimum 1.485 kata. Median kelas Netral hanya 9 kata (Negatif 20, Positif 18), sehingga model berisiko belajar jalan pintas "komentar pendek = Netral".
- Kolom `Commenter Name` dan `Commenter ID` adalah data pribadi. Kolom ini tidak ditampilkan di output publik dan tidak dipakai sebagai fitur.

## Metodologi

```mermaid
flowchart LR
    A[Kaggle CSV<br/>5.035 baris] --> B[Inspeksi dan EDA]
    B --> C[Cleaning<br/>validasi label, dedup]
    C --> D[Normalisasi teks<br/>ramah BERT]
    D --> E[Split stratified<br/>70/15/15]
    E --> F[Baseline<br/>TF-IDF + LR]
    E --> G[Fine-tuning<br/>IndoBERT-lite E0-E5]
    F --> H[Pilih model<br/>Macro F1 validasi]
    G --> H
    H --> I[Evaluasi sekali<br/>data uji]
    I --> J[Analisis kesalahan]
    I --> K[Hugging Face Hub]
    K --> L[Aplikasi Streamlit]
```

### 1. Pembersihan data

Dijalankan oleh `mbg_core.prepare_dataset` dengan urutan: validasi label, normalisasi teks, hapus baris kosong, hapus duplikat (berdasarkan teks yang sudah dinormalisasi, simpan kemunculan pertama).

| Langkah | Hasil | Alasan |
|---|---|---|
| Validasi label (`negative/neutral/positive`) | 0 baris dibuang | Mencegah kelas tak dikenal masuk pelatihan |
| Hapus baris kosong setelah normalisasi | 0 baris | Baris kosong tidak membawa informasi |
| Hapus duplikat teks | 39 baris | Duplikat di train dan test menyebabkan kebocoran data |
| Tidak ada baris dibuang berdasarkan isi atau label | 5.035 menjadi 4.996 | Menjaga distribusi asli. Label meragukan ditangani lewat eksperimen E5, bukan dibuang diam-diam |

### 2. Normalisasi teks (ramah BERT)

IndoBERT dilatih pada teks alami, sehingga preprocessing yang agresif justru merusak representasinya.

| Dilakukan | Alasan |
|---|---|
| Decode entitas HTML dan hapus tag sisa | Ditemukan di 342 baris. `&quot;` bukan bagian bahasa |
| Normalisasi Unicode NFKC | Menyamakan huruf "fancy" atau lebar penuh dengan huruf biasa |
| Hapus URL, ganti mention dengan `@user` | Tidak bermakna sentimen, dan mention adalah data pribadi |
| 20 emoji yang paling sering muncul diganti nama deskriptifnya (misalnya "jempol ke atas") | Vocab IndoBERT berbasis teks sehingga emoji menjadi `[UNK]` (diverifikasi di notebook). Dipetakan ke **nama**, bukan kata sentimen, agar tidak menyuntikkan label buatan sendiri |
| Huruf berulang 4 kali atau lebih dipangkas jadi 3 | Penekanan tetap ada ("mantappp") tetapi token tidak meledak |

| Sengaja tidak dilakukan | Alasan |
|---|---|
| Lowercase manual | Tokenizer uncased sudah melakukannya |
| Stemming | Menghilangkan nuansa ("dibohongi" vs "bohong") dan tidak dibutuhkan model subword |
| Hapus stopword | Daftar stopword umum memuat kata negasi (*tidak, bukan, belum, jangan*) yang membalik sentimen. Kata-kata ini muncul ratusan kali di data |
| Hapus tanda baca | Tanda "?!" membawa sikap |
| Normalisasi slang ke kata baku | Kamus slang yang tidak lengkap berisiko mengubah makna. Dampaknya dievaluasi di analisis kesalahan |

### 3. Tokenisasi

Tokenizer yang dimuat dengan `AutoTokenizer` ternyata menghasilkan `[UNK]` pada 77,8% token teks Indonesia biasa. Notebook memverifikasi hal ini lalu beralih otomatis ke `BertTokenizerFast` (WordPiece, uncased) sesuai kartu model, dengan rasio `[UNK]` 0,0. Panjang maksimal token (`MAX_LEN`) dipilih dari data sebagai kandidat terkecil yang menampung minimal 95% komentar tanpa terpotong: **128 token** (cakupan 95,52%). Rata-rata rasio token per kata adalah 1,6.

### 4. Pembagian data

Split **stratified 70/15/15** dengan seed 42, dilakukan **setelah** deduplikasi.

| Split | Negatif | Netral | Positif | Total |
|---|---|---|---|---|
| Train | 2.412 | 294 | 790 | 3.496 |
| Validation | 517 | 63 | 170 | 750 |
| Test | 517 | 63 | 170 | 750 |

Tidak ada teks yang tumpang tindih antar split. Sebanyak 113 dari 750 baris uji (15,1%) ditulis oleh komentator yang juga muncul di data latih. Ini dicatat sebagai keterbatasan.

### 5. Baseline

- **Majority class**: selalu menebak kelas terbanyak (batas bawah).
- **TF-IDF + Logistic Regression**: fitur kata (1-2 gram) digabung fitur karakter (2-5 gram, tahan terhadap typo dan slang), `sublinear_tf`. Dua versi: tanpa bobot dan `class_weight="balanced"`. Versi terbaik dipilih dari Macro F1 validasi.

Tanpa pembobotan, baseline hampir tidak pernah memprediksi Netral (F1 Netral validasi 0,1429, Macro F1 0,5359). Dengan `balanced`, F1 Netral naik ke 0,5035 dan Macro F1 ke 0,6777.

### 6. IndoBERT-lite

`indobenchmark/indobert-lite-base-p1` adalah IndoBERT varian *lite* berarsitektur ALBERT (11.685.891 parameter, uncased, dilatih pada korpus Indo4B, lisensi MIT). ALBERT berhemat parameter lewat *factorized embedding* dan *cross-layer parameter sharing*. Kepala klasifikasi baru (linear 768 ke 3 kelas) ditambahkan di atas representasi `[CLS]` dan dilatih bersama seluruh encoder (*full fine-tuning*).

Alasan pemilihan: berbahasa Indonesia, sekitar 10 kali lebih kecil daripada IndoBERT-base sehingga cepat dilatih dan ringan dimuat di Streamlit Community Cloud. Konsekuensinya, kapasitasnya lebih rendah dan korpus pretraining-nya bukan media sosial.

Pengaturan pelatihan (loop PyTorch ditulis eksplisit, tanpa `Trainer`):

| Komponen | Nilai |
|---|---|
| Optimizer | AdamW, learning rate 2e-5, weight decay 0,01 (tidak diterapkan pada bias dan LayerNorm) |
| Scheduler | Linear dengan warmup 10% langkah |
| Epoch maksimum / batch | 5 / 32, *early stopping* patience 2 pada Macro F1 validasi |
| Presisi | Mixed precision (fp16), *gradient clipping* norm 1,0 |
| Padding | Dinamis per batch (`DataCollatorWithPadding`) |
| Loss | Cross entropy dengan bobot kelas (bila eksperimen memakainya). Loss validasi selalu tanpa bobot agar bisa dibandingkan |
| Checkpoint | Terbaik berdasarkan Macro F1 validasi |
| Perangkat | Google Colab, Tesla T4, sekitar 16-26 detik per epoch |

## Eksperimen dan Validasi

Eksperimen terkontrol: semua hyperparameter lain identik, **hanya satu faktor yang berubah**, dan pemilihan berdasarkan Macro F1 validasi.

| ID | Strategi | Alasan |
|---|---|---|
| E0 | Tanpa penanganan | Kontrol |
| E1 | Weighted cross entropy, bobot `balanced` (Negatif 0,483, Netral 3,964, Positif 1,475) | Standar |
| E2 | Weighted cross entropy, bobot akar dari `balanced` | Bobot penuh bisa membuat model terlalu sering menebak Netral |
| E3 | Random oversampling kelas minoritas (hanya data latih) | Alternatif resampling. Risiko overfitting karena sampel Netral diulang sekitar 8 kali |
| E4 | Konfigurasi E1 dengan learning rate 5e-5 | Model keluarga ALBERT kadang butuh learning rate lebih besar |
| E5 | Konfigurasi E1 tanpa baris latih ber-`Confidence Score` < 0,6 | Menguji apakah mengurangi silver label yang meragukan membantu. Validasi dan uji **tidak** difilter agar adil |

E4 dan E5 dijalankan satu per satu di atas konfigurasi terbaik E0-E3 (yaitu E1), bukan kombinasi buta.

Hasil pada **data validasi**:

| Eksperimen | Ukuran latih | Epoch terbaik | Accuracy | Macro F1 | F1 Negatif | F1 Netral | F1 Positif |
|---|---|---|---|---|---|---|---|
| E0 | 3.496 | 3 | 0,8507 | 0,7570 | 0,9047 | 0,5854 | 0,7811 |
| E1 | 3.496 | 5 | 0,8427 | 0,7572 | 0,8994 | 0,6000 | 0,7722 |
| E2 | 3.496 | 5 | 0,8440 | 0,7454 | 0,9020 | 0,5692 | 0,7649 |
| E3 | 7.236 | 1 | 0,8347 | 0,7539 | 0,8915 | 0,6165 | 0,7535 |
| E4 | 3.496 | 4 | 0,8360 | 0,7505 | 0,8928 | 0,6080 | 0,7507 |
| **E5** | 3.172 | 4 | 0,8453 | **0,7619** | 0,8978 | 0,5867 | 0,8012 |

Model terpilih: **E5**. Perbedaan antar eksperimen sangat tipis (Macro F1 antara 0,7454 dan 0,7619) pada validasi yang kelas Netral-nya hanya 63 sampel, jadi pemenang E5 sebaiknya tidak dibaca sebagai bukti kuat bahwa membuang baris ber-confidence rendah selalu membantu. Gambar kurva pelatihan dan perbandingan confusion matrix tersedia di folder [`assets/`](assets/) setelah notebook dijalankan.

![Kurva pelatihan](assets/training_history.png)

![Distribusi sentimen](assets/sentiment_distribution.png)

![Confusion matrix model akhir dan baseline](assets/confusion_matrix_comparison.png)

## Analisis Kesalahan

Tingkat kesalahan model akhir pada data uji menurut karakteristik komentar:

| Kelompok komentar | Jumlah | Tingkat kesalahan |
|---|---|---|
| 3 kata atau kurang | 44 | **45,5%** |
| Silver label confidence < 0,6 | 63 | **57,1%** |
| Mengandung negasi | 283 | 11,7% |
| Mengandung emoji | 178 | 13,5% |
| Terpotong (lebih dari 128 token) | 21 | 14,3% |
| Silver label confidence ≥ 0,9 | 508 | 11,6% |
| **Seluruh data uji** | 750 | 21,3% |

Temuan:

- **Kualitas label sangat memengaruhi hasil.** Kesalahan melonjak menjadi 57,1% pada komentar yang label otomatisnya sendiri ragu (confidence < 0,6), tetapi hanya 11,6% pada yang yakin. Sebagian "kesalahan" model kemungkinan adalah kesalahan label.
- **Komentar sangat pendek paling bermasalah.** Dari 44 komentar berisi 3 kata atau kurang, label dataset adalah Negatif 26, Positif 10, Netral 8, tetapi model memprediksi Netral 24 kali. Ini mengonfirmasi dugaan awal bahwa model memakai jalan pintas "komentar pendek = Netral".
- **Pasangan yang paling sering tertukar:** Negatif diprediksi Netral (50), Negatif diprediksi Positif (44), dan Positif diprediksi Negatif (32).
- **Negasi bukan masalah utama.** Tingkat kesalahan pada komentar bernegasi (11,7%) lebih rendah daripada rata-rata keseluruhan, sejalan dengan keputusan tidak menghapus stopword negasi.
- **Sarkasme dan sentimen campuran** tetap sulit. Contoh salah berkeyakinan tinggi: "Nah bagus, agak waras sekarang elu bang" diprediksi Negatif dengan keyakinan 0,97 padahal label dataset berbeda.

## Keterbatasan dan Etika

1. Label adalah *silver label* dari model otomatis yang tidak terdokumentasi. Skor mengukur kesesuaian dengan label itu, bukan penilaian manusia.
2. Seluruh data berasal dari satu video YouTube. **Hasil tidak mewakili opini publik secara keseluruhan** dan tidak boleh dipakai untuk menyimpulkan sikap masyarakat terhadap program MBG.
3. Kelas Netral di data uji hanya 63 sampel, sehingga F1 Netral memiliki ketidakpastian besar.
4. Sebagian komentator muncul di data latih dan data uji sekaligus (15,1% baris uji).
5. Sarkasme, bahasa gaul baru, dan sentimen campuran masih sulit dikenali.
6. Lisensi dataset belum terverifikasi, sehingga dataset tidak didistribusikan ulang di repositori ini.
7. Data pribadi komentator (nama dan ID) tidak dipakai, tidak ditampilkan di aplikasi, dan tidak disertakan dalam berkas hasil unduhan. Mention di dalam teks komentar dianonimkan menjadi `@user`.

## Struktur Repositori

```
mbg-insight/
├── app.py                                    # Aplikasi Streamlit (3 halaman)
├── mbg_core.py                               # Logika inti: preprocessing, validasi input, CSV, occlusion
├── requirements.txt                          # Dependensi (versi dipin sesuai notebook)
├── Ferdyon_Choirul_M_101012500093.ipynb      # Notebook pelatihan end-to-end
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml                           # Tema dan batas unggah berkas
├── assets/                                   # Gambar dan tabel hasil dari notebook
│   ├── sentiment_distribution.png
│   ├── comment_length.png
│   ├── token_length.png
│   ├── training_history.png
│   ├── confusion_matrix.png
│   ├── confusion_matrix_comparison.png
│   └── experiment_comparison.csv
└── tests/
    └── test_mbg_core.py                      # Uji unit tanpa GPU dan tanpa internet
```

Bobot model **tidak** disimpan di GitHub. Bobot berada di Hugging Face Hub dan dimuat oleh `app.py` saat aplikasi berjalan.

## Cara Menjalankan

### Aplikasi secara lokal

Disarankan Python 3.11.

```bash
git clone https://github.com/<username-github>/mbg-insight.git
cd mbg-insight
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Pada pemakaian pertama, aplikasi mengunduh model dari Hugging Face Hub (model berukuran puluhan MB, 11,7 juta parameter). Untuk memakai repo model lain, set variabel lingkungan `MBG_HF_REPO`:

```bash
MBG_HF_REPO=nama-akun/nama-repo streamlit run app.py
```

### Uji unit

```bash
pip install pytest
pytest -q
```

### Melatih ulang model (Google Colab)

1. Buka `Ferdyon_Choirul_M_101012500093.ipynb` di Google Colab.
2. **Runtime > Change runtime type > T4 GPU**.
3. Simpan token Hugging Face (hak akses *write*) di **Colab Secrets** dengan nama `HF_TOKEN`. Jangan pernah menempelkan token di sel kode.
4. **Run all.** Dataset diunduh otomatis dengan `kagglehub`. Jika gagal, unggah `comment_sentiment.csv` secara manual.
5. Notebook menyimpan model, tokenizer, konfigurasi, dan hasil evaluasi, lalu mengunggahnya ke Hugging Face Hub dan memuat ulang model dari Hub tanpa token sebagai verifikasi.

### Deploy ke Streamlit Community Cloud

1. Dorong repositori ini ke GitHub (publik).
2. Di [share.streamlit.io](https://share.streamlit.io), pilih **Create app**, isi repositori, branch, dan berkas utama `app.py`.
3. Di **Advanced settings**, pilih Python **3.11**. Kolom *Secrets* dibiarkan kosong karena repo model bersifat publik.
4. Klik **Deploy**. Pemuatan pertama dapat memakan waktu beberapa menit karena `torch` dan model diunduh.

Jika repo model dijadikan privat, tambahkan `HF_TOKEN = "hf_..."` (token hak akses *read*) di *Secrets*.

## Memakai Model dari Hugging Face

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import mbg_core as core            # normalisasi teks yang sama seperti saat pelatihan

repo = "Saikiii-skert/mbg-indobert"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForSequenceClassification.from_pretrained(repo).eval()

text = core.normalize_text("Programnya bagus, tapi pengawasannya harus diperketat.")
enc = tok(text, truncation=True, max_length=128, return_tensors="pt")
with torch.no_grad():
    probs = torch.softmax(model(**enc).logits, dim=-1)[0]

for label, p in zip(core.LABELS, probs):
    print(f"{label}: {p:.3f}")
```

## Reproduksibilitas

| Aspek | Nilai |
|---|---|
| Seed | 42 (Python, NumPy, PyTorch, Transformers; cuDNN deterministik) |
| Lingkungan pelatihan | torch 2.14.1, transformers 5.24.1, scikit-learn 1.6.1, pandas 2.2.3, Tesla T4 |
| Hash dataset | SHA-256 dicetak dan dibandingkan di notebook (lihat bagian [Dataset](#dataset)) |
| Konfigurasi | `training_config.json` dan `eval_results.json` tersimpan di repo model Hugging Face |
| Preprocessing | `mbg_core.py` identik di notebook dan aplikasi, serta diuji di `tests/` |

Hasil dapat sedikit berbeda jika dijalankan di perangkat keras atau versi pustaka yang lain, terutama pada kelas Netral yang sampelnya sedikit.

## Pengembangan Lanjutan

1. Audit dan relabel manual sebagian data untuk mendapatkan label emas (*gold label*).
2. Memperluas data ke banyak video dan kanal agar lebih representatif.
3. Membandingkan dengan IndoBERTweet atau IndoBERT-base, yang lebih besar tetapi berpotensi lebih paham bahasa media sosial.
4. Menangani komentar sangat pendek secara khusus, misalnya dengan ambang keyakinan atau kelas "tidak yakin".
5. Menambahkan normalisasi slang berbasis kamus yang dievaluasi terpisah.

## Tim

**Kelompok 3 · Proyek Akhir I · Cyber Academy Divisi AI · CPS Laboratory**

| Nama | NIM |
|---|---|
| Ferdyon Choirul M. | 101012500093 |
| Muhammad Zehan Royyan Wahyudi | *(isi)* |
| Muhammad Zubair | *(isi)* |

## Referensi

1. B. Wilie *et al.*, "IndoNLU: Benchmark and Resources for Evaluating Indonesian Natural Language Understanding," in *Proc. AACL-IJCNLP*, 2020. (Sumber IndoBERT dan korpus Indo4B.)
2. Z. Lan *et al.*, "ALBERT: A Lite BERT for Self-supervised Learning of Language Representations," in *Proc. ICLR*, 2020. (Arsitektur varian *lite*.)
3. J. Devlin *et al.*, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. NAACL-HLT*, 2019.
4. T. Wolf *et al.*, "Transformers: State-of-the-Art Natural Language Processing," in *Proc. EMNLP: System Demonstrations*, 2020.
5. dzikriraihan, "Indonesian YouTube Comments: MBG Program," Kaggle, 2026. Tersedia: https://www.kaggle.com/datasets/dzikriraihan/indonesian-youtube-comments-mbg-program
