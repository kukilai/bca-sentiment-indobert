<div align="center">

<img src="static/og_thumbnail.png" alt="Analisis Sentimen BCA Mobile — IndoBERT" width="760" />

# Analisis Sentimen Ulasan BCA Mobile (IndoBERT)

Sistem web klasifikasi sentimen ulasan aplikasi **BCA Mobile** (Google Play Store) berbasis arsitektur Deep Learning Transformer **IndoBERT (`indobenchmark/indobert-base-p1`)** yang dioptimalkan dengan **ONNX Runtime (INT8)**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-00529C?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![IndoBERT](https://img.shields.io/badge/Transformer-IndoBERT%20Base%20P1-059669?style=for-the-badge)](https://huggingface.co/indobenchmark/indobert-base-p1)
[![ONNX Runtime](https://img.shields.io/badge/Runtime-ONNX%20INT8-0F172A?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-91.94%25-00529C?style=for-the-badge)](#performa-model--dataset)

</div>

---

## Ringkasan Proyek

Aplikasi ini dikembangkan untuk memenuhi proyek mata kuliah **Informatika Sosial (Semester 5)**. Model Transformer dilatih (*fine-tuned*) pada **175.030 ulasan unik Google Play Store BCA Mobile** yang telah dibersihkan dari emoji/nilai kosong serta diseimbangkan secara proporsional (**50% Positif / Bintang 5** dan **50% Negatif / Bintang 1**).

> [!NOTE]
> Inferensi di sisi web menggunakan **ONNX Runtime (INT8)** alih-alih PyTorch penuh sehingga konsumsi RAM turun menjadi kurang dari 350 MB, sangat cepat di CPU, dan dapat di-hosting secara gratis di **Streamlit Community Cloud** tanpa kehilangan akurasi.

---

## Fitur Utama

| Fitur | Deskripsi |
| :--- | :--- |
| **Prediksi Teks Tunggal & Confidence Score** | Klasifikasi sentimen `Positif` / `Negatif` secara real-time lengkap dengan persentase probabilitas masing-masing kelas, visualisasi progress bar, waktu inferensi, serta tabel riwayat sesi. |
| **Batch Prediction (CSV & Excel)** | Unggah file `.csv`, `.xlsx`, atau `.xls` hingga 2.000 baris sekaligus, deteksi kolom teks otomatis, pratinjau hasil dengan filter kelas, dan tombol **Download Hasil (CSV)**. |
| **Dashboard Visualisasi Otomatis** | Secara otomatis menghasilkan **Donut/Pie Chart**, **Bar Chart** distribusi jumlah sentimen, serta **2 WordCloud terpisah** (WordCloud ulasan Positif dan Negatif). |
| **Penanganan Error & Sampel Demo** | Validasi otomatis untuk input kosong, format file tidak sesuai, file kosong, atau kolom teks tidak valid. Dilengkapi file sampel siap demo `sampel_demo_bca_mobile.csv` (50 ulasan). |

---

## Performa Model & Dataset

### Ringkasan Dataset & Evaluasi (Test Set: 26.255 Ulasan)

| Metrik / Parameter | Nilai |
| :--- | :--- |
| **Sumber Data** | Google Play Store — BCA Mobile (`com.bca`, `lang=id`) |
| **Total Dataset Seimbang** | `175.030` ulasan unik (`87.512` Positif & `87.518` Negatif) |
| **Pembagian Data** | 70% Train (`122.521`) / 15% Val (`26.254`) / 15% Test (`26.255`) |
| **Base Model** | `indobenchmark/indobert-base-p1` (`max_length=128`, `fp16`, 3 Epoch) |
| **Test Accuracy** | **91.94%** |
| **Test Precision** | **92.09%** |
| **Test Recall** | **91.94%** |
| **Test F1-Score** | **91.94%** |

### Perbandingan PyTorch FP32 vs ONNX INT8

| Model Runtime | Ukuran File | Sampel Positif | Sampel Negatif (Lampu Merah) | Sampel Negatif (Verifikasi) |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | ~475 MB | Pos `99.76%` | Neg `97.21%` | Neg `99.17%` |
| **ONNX INT8** | **119.48 MB** | Pos `99.76%` | Neg `97.22%` | Neg `99.18%` |

> [!TIP]
> Selisih probabilitas antara model asli PyTorch FP32 dan ONNX INT8 berada di bawah `0.01%`, namun ukuran file menyusut hingga **4x lebih kecil** sehingga ideal untuk deployment cloud gratis.

---

## Struktur Direktori

```text
streamlit_app/
├── .streamlit/
│   └── config.toml                 # Tema flat warna BCA Mobile & static serving
├── static/
│   ├── icon.png                    # Favicon aplikasi (256x256)
│   └── og_thumbnail.png            # Thumbnail Open Graph / pratinjau tautan (1200x630)
├── .env.example                    # Template variabel environment
├── .gitignore                      # Daftar file yang diabaikan Git
├── README.md                       # Dokumentasi proyek
├── requirements.txt                # Dependensi Python ringan (tanpa PyTorch)
├── sampel_demo_bca_mobile.csv      # 50 baris ulasan sampel untuk live demo kelas
└── streamlit_app.py                # Aplikasi utama Streamlit
```

---

## Variabel Environment

Salin `.env.example` menjadi `.env` saat menjalankan secara lokal, atau masukkan ke menu **App Settings -> Secrets** pada Streamlit Community Cloud.

| Variabel | Wajib | Default | Keterangan |
| :--- | :---: | :--- | :--- |
| `HF_MODEL_REPO` | Ya (saat deploy cloud) | `yahud9/bca-mobile-indobert-onnx` | ID repositori Hugging Face Model Hub yang menyimpan `model_quantized.onnx`, `tokenizer.json`, dan `model_info.json`. |
| `HF_TOKEN` | Tidak | *(kosong)* | Access Token Hugging Face. Hanya dibutuhkan jika repositori model dibuat **Private**. |
| `MAX_BATCH_ROWS` | Tidak | `2000` | Batas maksimal jumlah baris per sekali unggah pada fitur Batch Prediction. |

> [!IMPORTANT]
> Jangan pernah mengunggah file `.env` yang berisi token rahasia maupun file model `.onnx` (>100 MB) ke repositori GitHub. Pastikan keduanya tetap tercantum di dalam `.gitignore`.

---

## Instalasi & Menjalankan Secara Lokal

### 1. Clone Repositori & Pasang Dependensi

```bash
git clone https://github.com/USERNAME_GITHUB/bca-sentiment-indobert.git
cd bca-sentiment-indobert
pip install -r requirements.txt
```

### 2. Konfigurasi Environment

```bash
cp .env.example .env
```

Ubah isi `.env` dengan ID repositori Hugging Face Model Hub Anda:

```env
HF_MODEL_REPO=yahud9/bca-mobile-indobert-onnx
HF_TOKEN=
MAX_BATCH_ROWS=2000
```

### 3. Jalankan Aplikasi

```bash
streamlit run streamlit_app.py
```

Aplikasi akan terbuka otomatis pada `http://localhost:8501`.

---

## Panduan Deployment ke Streamlit Community Cloud

### Langkah 1: Unggah Model ke Hugging Face Model Hub

1. Repositori model publik tersedia di [huggingface.co/yahud9/bca-mobile-indobert-onnx](https://huggingface.co/yahud9/bca-mobile-indobert-onnx).
2. Unggah 5 file hasil konversi ONNX (`model_quantized.onnx`, `tokenizer.json`, `tokenizer_config.json`, `config.json`, `model_info.json`) ke tab **Files and versions**.

### Langkah 2: Deploy di `share.streamlit.io`

1. Push seluruh isi folder `streamlit_app/` ke repositori GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io/), klik **Create app**, lalu pilih repositori, branch `main`, dan main file `streamlit_app.py`.
3. Buka **Advanced settings -> Secrets** dan tambahkan konfigurasi berikut:

```toml
HF_MODEL_REPO = "yahud9/bca-mobile-indobert-onnx"
MAX_BATCH_ROWS = "2000"
```

4. Klik **Deploy**.

> [!WARNING]
> Pada saat aplikasi pertama kali bangun di Streamlit Community Cloud, proses pengunduhan model `model_quantized.onnx` (~119 MB) dari Hugging Face membutuhkan waktu sekitar 10–20 detik. Setelah ter-cache oleh `@st.cache_resource`, seluruh prediksi berikutnya berjalan instan.

---

## Skenario Pengujian & Demo

Gunakan file `sampel_demo_bca_mobile.csv` (tersedia langsung melalui tombol **Unduh CSV Sampel Demo** pada Tab 2) untuk menguji:

1. **Tab 1 (Prediksi Teks Tunggal)**: Uji contoh kalimat positif (*Cepat & Praktis*, *Fitur QRIS*), negatif (*Lampu Merah*, *Verifikasi Gagal*), serta input kosong untuk memverifikasi penanganan error.
2. **Tab 2 (Batch Prediction & Dashboard)**: Unggah `sampel_demo_bca_mobile.csv`, pastikan grafik Donut/Bar Chart dan WordCloud Positif & Negatif muncul otomatis, lalu klik **Download Hasil Prediksi (CSV)**.
