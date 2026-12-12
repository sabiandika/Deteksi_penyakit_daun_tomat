# UAS Pengolahan Citra Digital — Klasifikasi Penyakit Daun Tomat

**Nama:** Sabiandika  
**Mata Kuliah:** Pengolahan Citra Digital (UAS)  
**Dataset:** Roboflow Pascal VOC (`tomato-leaf-diseases-0n4pp/tomato-n9beu/v4`, 1.001 citra, 10 kelas)  
**Model:** `ResNet-18` (Non-MobileNet, 100 Epoch) — Bobot Terbaik: `runs/resnet18_from_scratch_cuda/Best.pt`

---

## Ringkasan Hasil Model

| Metrik | Nilai |
|---|---|
| Arsitektur | ResNet-18 (11.18M parameter, Non-MobileNet) |
| Total Epoch / Epoch Terbaik | 100 Epoch / Best di Epoch ke-84 |
| Validation Accuracy / Macro F1 | **91.50%** / **91.98%** |
| **Test Accuracy** | **93.00%** |
| **Test Macro F1** | **92.89%** |
| File Bobot Model | `runs/resnet18_from_scratch_cuda/Best.pt` (~42.65 MB) |

---

## Struktur Folder (`UAS_SABIANDIKA_PCD/`)

```text
UAS_SABIANDIKA_PCD/
├── training/
│   ├── UAS_PCD_ResNet18_Lengkap.ipynb  # Notebook lengkap (EDA, PCD, Augmentasi, ResNet-18, Training 100 Epoch, Validasi & Testing, Grad-CAM)
│   └── Test_External.jpg               # Contoh foto daun tomat di luar dataset untuk uji inferensi
├── streamlit_app/
│   ├── app.py                          # Aplikasi web Streamlit (Prediksi, Grad-CAM, Kurva Training, Confusion Matrix, Info Dataset)
│   ├── model_utils.py                  # Loader Best.pt, inferensi (+TTA), Grad-CAM, fallback webcam OpenCV, info 10 penyakit
│   ├── sample_test_images/             # 22 sampel ringan Test Set (~1.4 MB) agar fitur "Coba Sampel Test Set" jalan di Cloud & lokal
│   └── .streamlit/config.toml          # Konfigurasi tema Streamlit
├── runs/
│   ├── latest_run.json                 # Penunjuk otomatis ke folder model terbaru
│   └── resnet18_from_scratch_cuda/     # Best.pt, grafik evaluasi (.png), laporan (.csv), dan metadata (.json)
├── jalankan_streamlit.bat              # Launcher 1-klik untuk Windows
├── packages.txt                        # Dependensi sistem Linux (untuk deploy Streamlit Cloud)
├── requirements.txt                    # Daftar library Python
└── README.md
```

> **Catatan Dataset:** Dataset Roboflow tidak disertakan di dalam folder arsip agar ukuran `.zip`/`.rar` tetap ringan. Notebook dapat mengunduh dataset secara otomatis saat dijalankan di Google Colab maupun lokal.

---

## Cara Menjalankan Aplikasi Web (Streamlit)

1. Buka terminal di dalam folder `UAS_SABIANDIKA_PCD/`.
2. Install dependensi Python (jika belum terpasang):
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run streamlit_app/app.py
   ```
   *(Di Windows, bisa juga langsung klik dua kali `jalankan_streamlit.bat`.)*
4. Buka **`http://localhost:8501`** di browser (Chrome/Edge).

> **Catatan Kamera:** Untuk menggunakan fitur **Ambil dari Kamera**, akses melalui `http://localhost:8501` (atau URL `https://` hasil deploy). Jika browser memblokir izin kamera di lokal, tersedia opsi fallback **Kamera Lokal (OpenCV)**.

---

## Cara Menjalankan Notebook Training

1. Buka `training/UAS_PCD_ResNet18_Lengkap.ipynb` di **Google Colab** (aktifkan GPU `T4`) atau Jupyter/VS Code lokal.
2. Klik **Run All** — seluruh tahapan dari pengunduhan dataset, EDA, pelatihan 100 epoch, evaluasi validasi & testing, Grad-CAM, hingga penyimpanan `Best.pt` berjalan otomatis.

---

## Deploy ke Streamlit Community Cloud

1. Push folder `UAS_SABIANDIKA_PCD/` ke repository GitHub (pastikan `runs/`, `Best.pt`, `requirements.txt`, dan `packages.txt` ikut ter-push; `.venv/` sudah diabaikan lewat `.gitignore`).
2. Buka [share.streamlit.io](https://share.streamlit.io) → pilih repository → isi **Main file path** dengan `streamlit_app/app.py` → klik **Deploy**.
