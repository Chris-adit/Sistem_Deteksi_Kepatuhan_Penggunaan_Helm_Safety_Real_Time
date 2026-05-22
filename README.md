# ⛑️ Sistem Deteksi Kepatuhan Helm Safety – Streamlit App

Aplikasi web real-time untuk mendeteksi kepatuhan penggunaan helm keselamatan menggunakan YOLOv8.

---

## 🚀 Cara Deploy

### 1. Persiapan File
Pastikan kamu punya file hasil training:
```
best.pt   ← dari runs/detect/train/weights/best.pt
```
Letakkan `best.pt` di folder yang sama dengan `app.py`.

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Jalankan Aplikasi

```bash
streamlit run app.py
```

Buka browser ke: **http://localhost:8501**

---

## ☁️ Deploy ke Streamlit Cloud (Gratis)

1. Push semua file ke GitHub repo kamu:
   ```
   helm_detection_app/
   ├── app.py
   ├── requirements.txt
   ├── README.md
   └── best.pt          ← upload ke repo atau gunakan fitur upload di sidebar
   ```

2. Buka [share.streamlit.io](https://share.streamlit.io)

3. Connect repo GitHub → pilih `app.py` sebagai entry point

4. Klik **Deploy!**

> **Catatan:** File `best.pt` bisa diupload langsung melalui sidebar aplikasi,
> sehingga kamu tidak perlu commit ke GitHub (hemat storage).

---

## 📁 Struktur Folder

```
helm_detection_app/
├── app.py            ← Aplikasi utama Streamlit
├── requirements.txt  ← Dependencies Python
├── README.md         ← Dokumentasi ini
└── best.pt           ← Model YOLOv8 (letakkan di sini)
```

---

## 🎯 Fitur Aplikasi

| Fitur | Keterangan |
|-------|-----------|
| 🖼️ Upload Gambar | Deteksi helm pada foto statis |
| 🎥 Upload Video | Analisis video frame-by-frame |
| 📷 Webcam Real-Time | Deteksi langsung dari kamera |
| 📊 Metrik Kepatuhan | Tampilan jumlah helm, tanpa helm, % kepatuhan |
| ⚠️ Status Alert | Aman / Waspada / Bahaya otomatis |
| ⚙️ Konfigurasi | Confidence & IoU bisa diatur lewat sidebar |

---

## 🧠 Model & Dataset

- **Arsitektur:** YOLOv8s (Small)
- **Dataset:** Hard Hat Workers
- **Kelas:** Helmet · NO-Helmet · Person
- **Training:** 25 epoch, imgsz=640

---

## 🛠️ Troubleshooting

**Model tidak terbaca?**
- Pastikan file `best.pt` ada di folder yang sama dengan `app.py`, atau
- Upload lewat sidebar: *"Atau Upload File Model (.pt)"*

**Webcam tidak bisa diakses?**
- Izinkan akses kamera di browser
- Pada deployment cloud, webcam tidak tersedia (gunakan upload gambar/video)

**Error saat install?**
```bash
pip install ultralytics==8.2.103 opencv-python-headless Pillow streamlit
```
