# UAS Pengolahan Citra Digital — Klasifikasi Penyakit Daun Tomat

Proyek ini melatih model klasifikasi 10 kelas penyakit daun tomat dari dataset **Roboflow Pascal VOC** (`tomato-leaf-diseases-0n4pp/tomato-n9beu/v4`):
- **Algoritma:** `ResNet-18` (Non-MobileNet)
- **Pelatihan:** 100 epoch penuh (seluruh epoch 1–100 tampil & tersimpan, lengkap dengan validasi & testing)
- **Web App:** Dashboard interaktif **Streamlit** untuk uji foto (upload file, kamera browser / webcam lokal OpenCV, atau sampel test set) + Grad-CAM + sidebar karakteristik dataset & insight pelatihan

## Struktur Folder (`UAS_SABIANDIKA_PCD/`)

```text
UAS_SABIANDIKA_PCD/
├── training/
│   └── UAS_PCD_ResNet18_Lengkap.ipynb  # Notebook mandiri (EDA, PCD, Augmentasi, ResNet-18, Training 100 Epoch, Evaluasi, Grad-CAM, Uji Foto)
├── streamlit_app/
│   ├── app.py                          # Dashboard web Streamlit + kamera browser & fallback OpenCV
│   ├── model_utils.py                  # Loader runs/ (.pt / .pth), inferensi (+TTA), Grad-CAM, webcam OpenCV, info 10 penyakit tomat
│   └── .streamlit/config.toml          # Tema tampilan Streamlit
├── runs/                               # Artefak hasil training (Best.pt, kurva, confusion matrix, CSV, JSON)
├── jalankan_streamlit.bat              # Launcher 1-klik di Windows (otomatis mendeteksi .venv atau global)
├── packages.txt                        # Dependensi sistem Linux untuk deploy Streamlit Cloud
├── requirements.txt
└── README.md
```

> **Catatan Dataset (Ringan untuk `.rar`/`.zip`):**  
> Dataset Roboflow disimpan di **luar** `UAS_SABIANDIKA_PCD` (`../tomato-4`), sehingga saat folder `UAS_SABIANDIKA_PCD` dikompres menjadi `.zip`/`.rar`, ukurannya tetap ringan.

## Cara Menjalankan

### 1. Training Notebook (`UAS_PCD_ResNet18_Lengkap.ipynb`)
1. Buka `training/UAS_PCD_ResNet18_Lengkap.ipynb` (di Google Colab atau lokal dengan kernel **`Python 3 (.venv CUDA - UAS PCD)`**).
2. Klik **Run All** dari bagian awal sampai akhir → lalu simpan (`Ctrl + S`). Seluruh artefak otomatis tersimpan di folder `runs/`.

### 2. Menjalankan Aplikasi Web Streamlit
Buka terminal di dalam folder `UAS_SABIANDIKA_PCD/`, install dependensi (jika belum), lalu jalankan:
```bash
pip install -r requirements.txt
streamlit run streamlit_app/app.py
```
Atau masuk ke folder `streamlit_app/`:
```bash
cd streamlit_app
streamlit run app.py
```
Di Windows, bisa juga langsung klik dua kali **`jalankan_streamlit.bat`**, lalu buka **`http://localhost:8501`** di browser.

### 3. Deploy ke Streamlit Community Cloud
1. Push folder `UAS_SABIANDIKA_PCD/` ke repository GitHub (pastikan `runs/` berisi `Best.pt`, `requirements.txt`, dan `packages.txt` ikut ter-upload; **jangan** upload folder `.venv/` atau dataset `tomato-4/`).
2. Buka [share.streamlit.io](https://share.streamlit.io) → pilih repository → atur **Main file path** menjadi `streamlit_app/app.py` → klik **Deploy**.
   *(Pada URL `https://` hasil deploy, fitur kamera browser `st.camera_input` juga otomatis berjalan aman.)*

## Checklist Ketentuan UAS Dosen
- [ ] Dataset dijalankan menggunakan **Google Colab**
- [ ] Proses training **100 epoch** menggunakan **model pretrained** (selain MobileNet, misal `ResNet18_Weights.DEFAULT`)
- [ ] Evaluasi lengkap sampai **validasi dan testing**
- [ ] Bobot terbaik disimpan sebagai **`Best.pt`** dan dipakai di aplikasi Streamlit
- [ ] Seluruh file dikumpulkan dalam 1 folder lalu dikompres **`.zip` / `.rar`**
- [ ] Dilakukan **steganografi** ke file gambar masing-masing mahasiswa sebelum dikirim sesuai jadwal UAS
